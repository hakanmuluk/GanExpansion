"""Evaluate a shared expansion on the exact native TwoRoom confirmation panel."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from tworoom_rgb.benchmark import summary, trial
from tworoom_rgb.environment import Scene, make_env
from visual_latent16.models import fingerprint
from visual_latent16.policy import Agent

from .model import load_policy, sha256
from .policy import RolloutPolicy
from .train import read, write_json
from .verify import require


class ExpansionAgent:
    """Expose the native benchmark's interface for a single shared policy."""
    def __init__(self, checkpoint, task, device):
        self.model, self.saved = load_policy(checkpoint, device)
        self.device = device
        self.task = task
        self.skill = self.model if task != 'base' else None
        self.bz = torch.zeros((1, 16), device=device)
        self.base_hidden = self.skill_hidden = None
        self.code = None
        self.initial_fingerprint = fingerprint(self.model)
        require(self.model.generator.config.hidden == 768 and
                self.model.generator.config.z_dim == 16 and
                self.model.info['image_size'] == 256,
                'Wrong released TwoRoom architecture')

    @torch.inference_mode()
    def predict(self, base_rgb, *, keepout_rgb=None, waypoint_rgb=None):
        marked = keepout_rgb if self.task == 'keepout' else waypoint_rgb if self.task == 'waypoint' else None
        policy = RolloutPolicy(self.model, self.task, self.bz, self.device)
        policy.hidden = self.base_hidden
        result = policy.predict(base_rgb, marked)
        self.base_hidden = policy.hidden
        return result

    def verify(self):
        require(fingerprint(self.model) == self.initial_fingerprint, 'Evaluated policy changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--role', choices=('expanded-base', 'expanded-skill', 'original-base',
                                          'unadapted-skill', 'released-skill'), required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    cfg = read(args.config)
    require(sha256(args.base) == cfg['base_sha256'] and
            sha256(args.protocol) == cfg['protocol_sha256'], 'Wrong frozen inputs')
    expanded = args.role.startswith('expanded')
    require(bool(args.checkpoint) == (expanded or args.role == 'released-skill'),
            'Unexpected checkpoint for evaluation role')
    checkpoint = sha256(args.checkpoint) if args.checkpoint else None
    task = 'base' if args.role in ('expanded-base', 'original-base') else cfg['task']
    if args.role == 'released-skill':
        require(checkpoint == cfg['released_skill_sha256'], 'Wrong released reference adapter')
    torch.set_num_threads(1)
    if expanded:
        agent = ExpansionAgent(args.checkpoint, task, args.device)
        require(agent.saved['step'] == cfg['steps'], 'Evaluate the complete matched update budget')
    else:
        zero = np.zeros(16, np.float32)
        options = {task: args.checkpoint} if args.checkpoint else {}
        agent = Agent(args.base, case=task if args.checkpoint else 'base', base_z=zero, private_z=zero,
                      device=args.device, **options)
        require(agent.base.config.hidden == 768 and agent.base.config.z_dim == 16 and
                agent.base.config.action_dim == 5 and agent.base.config.horizon == 16 and
                agent.size == 256, 'Wrong released TwoRoom reference architecture')
    data = read(args.protocol)['splits']['heldout'][task]
    require(len(data['cases']) == 256 and sum(case['cross_room'] for case in data['cases']) == 128,
            'Expected the frozen balanced 256-case confirmation panel')
    env = make_env()
    rows = []
    before = time.monotonic()
    try:
        for index, case in enumerate(data['cases']):
            scene = Scene.from_manifest(case)
            require(bool((scene.start[0] < 112) != (scene.goal[0] < 112)) == case['cross_room'],
                    'Frozen room group changed')
            latent = np.random.SeedSequence([data['latent_seed'], index, 0, 1616])
            draws = np.random.default_rng(latent).standard_normal((2, 16)).astype(np.float32)
            outcome = trial(env, agent, scene, task, latent, 'fill')
            rows.append(dict(reset_seed=case['reset_seed'], cross_room=case['cross_room'],
                             base_z=draws[0].tolist(), private_z=draws[1].tolist(), **outcome))
        agent.verify()
    finally:
        env.close()
    report = dict(task=task, split='heldout', marker_appearance='fill', role=args.role,
                  protocol_sha256=cfg['protocol_sha256'], base_sha256=cfg['base_sha256'],
                  checkpoint_sha256=checkpoint, all=summary(rows),
                  same_room=summary(row for row in rows if not row['cross_room']),
                  cross_room=summary(row for row in rows if row['cross_room']),
                  seconds=time.monotonic()-before,
                  latent_use='base draw and fixed reserved W direction' if expanded else 'native released policy',
                  results=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print({key: report[key] for key in ('task', 'role', 'all', 'same_room', 'cross_room', 'seconds')}, flush=True)


if __name__ == '__main__':
    main()
