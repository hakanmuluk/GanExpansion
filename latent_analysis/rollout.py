"""Native inference rollouts with passive trajectory and latent instrumentation."""
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .plan import gaussian, SEED


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def reset_agent(agent, job):
    agent.bz = torch.as_tensor(job['base_z'], dtype=torch.float32, device=agent.device)[None]
    agent.code = torch.as_tensor(job['skill_z'], dtype=torch.float32, device=agent.device)[None]
    agent.base_hidden = agent.skill_hidden = None


def deployed_chunks(raw):
    result = raw.copy()
    result[..., 4] = np.where(result[..., 4] >= 0, 1., -1.)
    return result


class Recorder:
    """Capture native actions; geometry never enters this policy wrapper."""
    def __init__(self, agent, batch, job):
        self.agent = agent
        self.batch = batch
        self.job = job
        self.chunks = []
        self.probes = []
        self.initial_rgb_sha256 = None
        self.initial_marked_sha256 = None

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def predict(self, base_rgb, **kwargs):
        index = len(self.chunks)
        if index == 0:
            self.initial_rgb_sha256 = array_digest(base_rgb)
            marked = kwargs.get(f"{self.batch['task']}_rgb")
            self.initial_marked_sha256 = array_digest(marked) if marked is not None else None
        captured = []
        probe = self.job.get('probe', False) and index in (0, 4, 8, 12)
        if probe:
            def capture(module, args):
                captured.append(tuple(x.detach() for x in args))
            hook = self.agent.skill.actor.register_forward_pre_hook(capture)
            try:
                chunk = self.agent.predict(base_rgb, **kwargs)
            finally:
                hook.remove()
            if len(captured) != 1:
                raise RuntimeError('Expected exactly one native actor call at the probed observation')
            self.probes.append(self.fixed_probe(index, captured[0], chunk))
        else:
            chunk = self.agent.predict(base_rgb, **kwargs)
        assert chunk.shape == (16, 5) and np.isfinite(chunk).all()
        self.chunks.append(chunk.copy())
        return chunk

    @torch.inference_mode()
    def fixed_probe(self, index, captured, native_chunk):
        visual, base_z, skill_z, context = captured
        domain_id = 0 if self.batch['domain'] == 'cube' else 1
        task_id = 0 if self.batch['task'] == 'waypoint' else 1
        codes = np.stack([gaussian(SEED, 6, domain_id, task_id, self.batch['index'], index, i)
                          for i in range(16)])
        actor = self.agent.skill.actor
        # Replicate the same already encoded RGB and recurrent context. Keep
        # the original model, visual histories and the other latent fixed.
        variant = torch.as_tensor(codes, device=visual.device, dtype=visual.dtype)
        repeated_visual = visual.expand(len(codes), -1)
        repeated_context = context.expand(len(codes), -1)
        private = actor(repeated_visual, base_z.expand(len(codes), -1), variant, repeated_context)
        base = actor(repeated_visual, variant, skill_z.expand(len(codes), -1), repeated_context)
        first = actor(visual, base_z, skill_z, context)
        repeat = actor(visual, base_z, skill_z, context)
        gate_off = actor(repeated_visual, variant, skill_z.expand(len(codes), -1),
                         repeated_context, gate=0)
        raw_private = private.detach().cpu().numpy()
        raw_base = base.detach().cpu().numpy()
        reference = deployed_chunks(first.detach().cpu().numpy()[0])
        return dict(chunk_index=index, action_step=index * 8, probe_codes=codes.tolist(),
                    raw_private_chunks=raw_private.tolist(),raw_base_chunks=raw_base.tolist(),
                    raw_gate_off_base_chunks=gate_off.detach().cpu().numpy().tolist(),
                    native_chunk_max_abs_delta=float(np.max(np.abs(reference-native_chunk))),
                    identical_actor_max_abs_delta=float((first-repeat).abs().max().item()))


class CubeRunner:
    def __init__(self, repo, inputs, device):
        from cube_addons.env import make_env
        from visual_cube.render import Cameras
        self.env = make_env(256)
        self.camera = Cameras(self.env, 256, single_sample=True)
        self.repo, self.inputs, self.device = repo, inputs, device
        self.agents = {}

    def agent(self, job):
        from visual_latent16.policy import Agent
        seed = job.get('model_seed')
        if seed not in self.agents:
            checkpoint = self.repo/'models/waypoint.pt' if seed is None else self.inputs/f'deterministic-seed{seed}.pt'
            self.agents[seed] = Agent(self.repo/'models/base.pt',case='waypoint',waypoint=checkpoint,
                                      base_z=job['base_z'],private_z=job['skill_z'],device=self.device)
        agent = self.agents[seed]
        reset_agent(agent,job)
        return agent

    def run(self, batch, job):
        from cube_addons import env as native_env
        from cube_addons.probe import case, constraint
        from cube_addons.geometry import segment_distance
        from visual_cube.evaluate import episode

        scene, style = case(self.env,batch['reset_seed'])
        start, goal = scene['initial_cube'],scene['goal']
        spec = constraint(scene,style,'waypoint',batch['reset_seed'])
        initial = self.env.get_reset_info()
        cube = [start.copy()]
        ee = [np.asarray(initial['proprio/effector_pos']).copy()]
        minimum = float(np.linalg.norm(start-spec[:3]))
        path_length = 0.
        original = native_env.step_traced
        start_time = float(self.env._data.time)
        recorder = Recorder(self.agent(job),batch,job)

        def trace(env, action):
            nonlocal path_length, minimum
            result, path = original(env, action)
            info = result[-1]
            cube.append(info['privileged/block_0_pos'].copy())
            ee.append(info['proprio/effector_pos'].copy())
            path_length += float(np.linalg.norm(np.diff(path,axis=0),axis=-1).sum())
            if len(path)>1:
                minimum = min(minimum,float(segment_distance(path[:-1],path[1:],spec[:3]).min()))
            return result,path

        with patch.object(native_env,'step_traced',trace):
            score = episode(self.env,self.camera,recorder,start,goal,spec=spec,skill='waypoint')
        assert len(cube)==len(ee)==score['steps']+1
        return dict(**job,**score,initial_state_sha256=array_digest(scene['initial_state']),
                    initial_rgb_sha256=recorder.initial_rgb_sha256,
                    initial_marked_sha256=recorder.initial_marked_sha256,
                    start=start.tolist(),goal=goal.tolist(),waypoint=spec.tolist(),
                    min_cube_waypoint_m=minimum,cube_path_length_m=path_length,
                    ee_path_length_m=float(np.linalg.norm(np.diff(ee,axis=0),axis=-1).sum()),
                    duration_seconds=float(self.env._data.time-start_time),fixed_probes=recorder.probes), {
                        'cube':np.asarray(cube,np.float32),
                        'ee':np.asarray(ee,np.float32),
                        'chunks':np.asarray(recorder.chunks,np.float32)}

    def close(self):
        from cube.cube_gan.env import close_env
        self.camera.close()
        close_env(self.env)


class RoomRunner:
    def __init__(self, repo, device):
        from tworoom_rgb.environment import make_env
        self.env = make_env()
        self.repo,self.device = repo,device
        self.agents = {}

    def agent(self, task, job):
        from visual_latent16.policy import Agent
        if task not in self.agents:
            self.agents[task]=Agent(self.repo/'models/tworoom/base.pt',case=task,
                **{task:self.repo/f'models/tworoom/{task}.pt'},base_z=job['base_z'],
                private_z=job['skill_z'],device=self.device)
        agent=self.agents[task]
        reset_agent(agent,job)
        return agent

    def run(self,batch,job):
        # Match tworoom_rgb.benchmark.trial step-for-step, replacing solely
        # the episode-level latent sampler and recording post-step positions.
        from tworoom_rgb.environment import MAX_STEPS,REOBSERVE,Outcome,Scene,mark,observe,reset
        import time
        task=batch['task']
        scene=Scene.from_manifest(batch['scene'])
        recorder=Recorder(self.agent(task,job),batch,job)
        reset(self.env,scene)
        overlay=mark(scene,task,(self.env.IMG_SIZE,self.env.IMG_SIZE),appearance='fill')
        position=scene.start
        positions=[position.copy()]
        outcome=Outcome(scene)
        started=time.perf_counter()
        for step in range(MAX_STEPS):
            if step % REOBSERVE == 0:
                rgb,marked=observe(self.env,overlay)
                chunk=recorder.predict(rgb,**{f'{task}_rgb':marked})
            action=chunk[step%REOBSERVE,:2]
            state,_,reached_goal,_,_=self.env.step(action)
            next_position=state[:2].numpy()
            outcome.update(position,action,next_position,bool(reached_goal))
            position=next_position
            positions.append(position.copy())
            if reached_goal:
                break
        recorder.verify()
        success=outcome.success(task)
        return dict(**job,success=success,strict=success and not outcome.wall_contacts,
                    reached_goal=outcome.reached_goal,visited_waypoint=bool(outcome.visited),
                    entered_goal_early=bool(outcome.entered_goal_early),
                    keepout_violation=bool(outcome.keepout_violation),wall_contacts=outcome.wall_contacts,
                    steps=step+1,distance_to_goal=float(np.linalg.norm(position-scene.goal)),
                    path_length=float(np.linalg.norm(np.diff(positions,axis=0),axis=-1).sum()),
                    initial_rgb_sha256=recorder.initial_rgb_sha256,
                    initial_marked_sha256=recorder.initial_marked_sha256,
                    wall_seconds=time.perf_counter()-started,fixed_probes=recorder.probes), {
                        'positions':np.asarray(positions,np.float32),
                        'chunks':np.asarray(recorder.chunks,np.float32)}

    def close(self):
        self.env.close()
