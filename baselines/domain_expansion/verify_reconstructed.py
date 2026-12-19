"""Verify fresh Cube replay renders while preserving the released training membership."""
import argparse
from pathlib import Path

import torch

from rgb_cube.benchmark import PROTOCOL, cases
from .train import read, write_json
from .verify import require, verify_hash, verify_source
from .verify_remaining import verify_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'base', 'released-skill', 'target', 'target-recipe', 'out', 'config-out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--source-data', type=Path)
    parser.add_argument('--source-recipe', type=Path)
    args = parser.parse_args()
    if bool(args.source_data) != bool(args.source_recipe):
        parser.error('Supply both source replay inputs for full expansion, or neither for source-data-free')
    cfg = read(args.config)
    require(cfg['domain'] == 'cube', 'Use a released Cube configuration')
    task = cfg['task']
    catalog = read(Path(__file__).resolve().parents[2] / 'rgb_cube/assets.json')
    recipe = next(asset for asset in catalog['assets'] if asset['name'] == f'{task}-replay.tar.gz')
    # A new render is authenticated against the original actions and membership.
    # Do not label it as the exact archived observation corpus.
    cfg['target_replay_recipe_sha256'] = recipe['sha256']
    cfg.pop('source_training_receipt_sha256', None)
    cfg['fresh_rgb_replay'] = True
    verify_hash(args.base, cfg['base_sha256'])
    verify_hash(args.released_skill, cfg['released_skill_sha256'])
    verify_hash(PROTOCOL, cfg['protocol_sha256'])
    comparator = torch.load(args.released_skill, weights_only=True, map_location='cpu')
    require(comparator['step'] == cfg['steps'] and comparator['task'] == task,
            'Target exposure must match the released selected checkpoint')
    target = verify_target(args.target.resolve(), args.target_recipe, cfg)
    receipt = dict(
        base_sha256=cfg['base_sha256'], released_skill_sha256=cfg['released_skill_sha256'],
        protocol_sha256=cfg['protocol_sha256'], target=target, training_only=True,
        target_updates=cfg['steps'], target_batch=cfg['batch'], target_seed=cfg['seed'],
        fresh_rgb_replay=True,
    )
    if args.source_data:
        heldout = {seed for row in cases()['cases'].values() for seed in row['reset_seeds']}
        receipt['source'] = verify_source(args.source_recipe, args.source_data.resolve(), cfg, heldout)
    else:
        receipt['source_data_free'] = True
        receipt['alignment_observations'] = 'target.images'
    for path in (args.out, args.config_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.config_out, cfg)
    write_json(args.out, receipt)
    print(f'Verified original {task} training membership and actions; fresh RGB receipt: {args.out}')


if __name__ == '__main__':
    main()
