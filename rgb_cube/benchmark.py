"""Run paired Cube evaluations using the frozen simulator resets and latent draws."""
import argparse
import importlib
import json
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PROTOCOL = Path(__file__).with_name("test_protocol.json")
SPATIAL = ("base", "waypoint", "keepout")
TASKS = (*SPATIAL, "tshape", "pushbox")
SETTINGS = ((62000101, 60101), (62001101, 61101), (62002101, 62101),
            (62003101, 63101), (62004101, 64101))
STATE = None


def cases():
    protocol = json.loads(PROTOCOL.read_text())
    for task, (start, latent) in zip(TASKS, SETTINGS):
        case = protocol["cases"][task]
        generated = dict(case, reset_seeds=list(range(start, start + 256)), latent_seed=latent)
        if generated != case:
            raise ValueError(f"Frozen {task} case generator differs from the reported split")
        protocol["cases"][task] = generated
    return protocol


def initialize(options):
    from types import SimpleNamespace
    import torch
    from visual_cube.render import Cameras

    global STATE
    torch.set_num_threads(1)
    a = SimpleNamespace(**options)
    if a.task in SPATIAL:
        from cube_addons.env import make_env
        env = make_env(256)
    else:
        from visual_object_skills.env import ObjectEnv
        env = ObjectEnv(a.task, 256)
    STATE = a, env, Cameras(env, 256, single_sample=True)
    Finalize(None, close_state, exitpriority=10)


def close_state():
    from cube.cube_gan.env import close_env

    global STATE
    if STATE is not None:
        _, env, camera = STATE
        STATE = None
        try:
            camera.close()
        finally:
            close_env(env)


class PairedCamera:
    def __init__(self, camera, skill, spec):
        self.camera = camera
        self.skill = skill
        self.spec = spec

    def observe(self):
        base = self.camera.observe()
        self.camera.observe(self.skill, self.spec)
        return base


def baseline(factory_spec, **context):
    module, _, name = factory_spec.partition(":")
    if not module or not name:
        raise ValueError("Use --policy package.module:factory")
    return getattr(importlib.import_module(module), name)(**context)


class ExternalPolicy:
    def __init__(self, factory_spec, **context):
        task = context["task"]
        self.k = task == "keepout" or None
        self.w = task == "waypoint" or None
        self.agent = baseline(factory_spec, **context)

    def predict(self, base_rgb, *, keepout_rgb=None, waypoint_rgb=None, skill_rgb=None):
        import numpy as np

        own = keepout_rgb if keepout_rgb is not None else waypoint_rgb
        own = own if own is not None else skill_rgb
        if own is None and self.k is None and self.w is None:
            own = base_rgb
        prediction = np.asarray(self.agent.predict(base_rgb, own), dtype=np.float32)
        if prediction.shape != (16, 5) or not np.isfinite(prediction).all():
            raise ValueError("A baseline must return a finite (16, 5) chunk")
        return prediction

    def verify(self):
        pass


def run(job):
    import numpy as np
    a, env, camera = STATE
    index, seed = job
    if a.task in SPATIAL:
        from cube.cube_gan.env import goal_position, reset_context
        from cube_addons.probe import case, constraint
        from visual_cube.evaluate import episode
        from visual_latent16.policy import Agent

        rng = np.random.default_rng(np.random.SeedSequence([a.latent_seed, index, 0, 1616]))
        base_z, private_z = rng.standard_normal((2, 16)).astype(np.float32)
        if a.task == "base":
            _, info = reset_context(env, seed, index % 5 + 1 if index < 128 else 0)
            initial, goal, spec = info["privileged/block_0_pos"].copy(), goal_position(env), None
        else:
            scene, style = case(env, seed)
            initial, goal = scene["initial_cube"], scene["goal"]
            spec = constraint(scene, style, a.task, seed)
        if a.policy:
            agent = ExternalPolicy(a.policy, task=a.task, base=a.base, checkpoint=a.checkpoint,
                                   device=a.device, base_z=base_z, skill_z=private_z)
        else:
            checkpoints = {a.task: a.checkpoint} if a.checkpoint else {}
            agent = Agent(a.base, case=a.task if a.checkpoint else "base",
                          base_z=base_z, private_z=private_z, device=a.device, **checkpoints)
        matched_view = PairedCamera(camera, a.task, spec) if a.task != "base" and not (a.policy or a.checkpoint) else camera
        result = episode(env, matched_view, agent, initial, goal, spec=spec,
                         skill=None if a.task == "base" else a.task)
        return dict(result, reset_seed=seed, code_index=0, base_z=base_z.tolist(), skill_z=private_z.tolist())

    from visual_object_skills import evaluate16 as native
    from visual_object_skills.policy16 import Agent16

    # Preserve the native transport audit and Gaussian schedule.
    a.style_seed, a.private_z_dim, a.execution_horizon = a.latent_seed, 16 if a.checkpoint or a.policy else 1, 8
    rng = np.random.default_rng(np.random.SeedSequence([seed, a.style_seed, 0, 0x4F424A45]))
    zeros = np.zeros(16, dtype=np.float32)
    if a.policy:
        agent = ExternalPolicy(a.policy, task=a.task, base=a.base, checkpoint=a.checkpoint, device=a.device,
                               base_z=rng.standard_normal(16).astype(np.float32),
                               skill_z=rng.standard_normal(16).astype(np.float32))
        agent.reset = lambda base_z, skill_z: None  # Factory supplied the same codes.
    else:
        agent = Agent16(a.base, a.checkpoint, zeros, np.zeros(a.private_z_dim, dtype=np.float32), a.device)
    camera.goal_marker_only = getattr(agent, "goal_marker_only", False)
    alternate = getattr(agent, "alternate_skill_camera", None)
    alternate_camera = None
    if alternate is not None:
        from visual_cube.render import Cameras
        alternate_camera = Cameras(env, 256, angles=(alternate,), single_sample=True)
    native.ENV, native.CAM, native.SKILL_CAM, native.ARGS, native.AGENT = env, camera, alternate_camera, a, agent
    try:
        return dict(native.run((seed, 0)), reset_seed=seed, code_index=0)
    finally:
        if alternate_camera is not None:
            alternate_camera.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("cases", help="Regenerate the full fixed JSON reset specification")
    generate.add_argument("--out", type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="Run a released model or an RGB baseline on one frozen task")
    evaluate.add_argument("--task", choices=TASKS, required=True)
    evaluate.add_argument("--base", default="models/base.pt")
    evaluate.add_argument("--checkpoint", help="Optional compatible skill checkpoint")
    evaluate.add_argument("--policy", help="External RGB baseline factory as module:callable")
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--workers", type=int, default=2)
    evaluate.add_argument("--limit", type=int, default=256, help="Use a deterministic prefix for smoke tests")
    args = parser.parse_args()
    protocol = cases()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "cases":
        args.out.write_text(json.dumps(protocol, indent=2) + "\n")
        return
    if not 1 <= args.limit <= 256 or args.workers < 1:
        parser.error("--limit must be 1–256 and --workers must be positive")
    if args.task == "base" and args.checkpoint and not args.policy:
        parser.error("The base task uses --base; --checkpoint enables a skill adapter")
    if not Path(args.base).is_file():
        parser.error(f"Missing base checkpoint {args.base}. Run the asset downloader.")
    if args.checkpoint and not Path(args.checkpoint).is_file():
        parser.error(f"Missing checkpoint {args.checkpoint}")
    args.out.mkdir(exist_ok=False)
    case = protocol["cases"][args.task]
    options = {**vars(args), "latent_seed": case["latent_seed"]}
    jobs = list(enumerate(case["reset_seeds"][:args.limit]))
    if args.workers == 1:
        initialize(options)
        try:
            rows = list(map(run, jobs))
        finally:
            close_state()
    else:
        with mp.get_context("spawn").Pool(args.workers, initializer=initialize, initargs=(options,)) as pool:
            rows = list(pool.imap(run, jobs))
            pool.close()
            pool.join()
    assert [row["reset_seed"] for row in rows] == case["reset_seeds"][:args.limit]
    count = sum(bool(row["success"]) for row in rows)
    result = dict(task=args.task, successes=count, trials=len(rows), success_rate=count / len(rows),
                  full_frozen_split=len(rows) == 256, policy=args.policy, checkpoint=args.checkpoint)
    (args.out / "records.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
