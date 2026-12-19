"""Verify the released TwoRoom reconstruction recipe, immutable training bank and budgets."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from visual_cube16.dataset import Episodes

from .model import sha256
from .train import read, write_json
from .verify import require, verify_hash


def verify_recipe(path, cfg):
    verify_hash(path, cfg['source_recipe_sha256'])
    recipe = read(path)
    require(recipe['domain'] == 'tworoom', 'Wrong replay domain')
    repo = Path(__file__).resolve().parents[2]
    for name, expected in recipe['source_modules'].items():
        verify_hash(repo / name, expected)
    return recipe


def verify_panel(path, cfg, namespaces):
    verify_hash(path, cfg['protocol_sha256'])
    protocol = read(path)
    require(protocol['panel'] == 'independent_confirmation' and
            protocol['latent_dim'] == 16 and protocol['execution_horizon'] == 8 and
            protocol['action_horizon'] == 16 and protocol['timeout'] == 240,
            'Wrong frozen TwoRoom confirmation protocol')
    seeds = {case['reset_seed'] for split in protocol['splits'].values()
             for task in split.values() for case in task['cases']}
    require(not seeds.intersection(namespaces), 'Training namespace overlaps the frozen panels')
    for panel in protocol['splits']['heldout'].values():
        require(len(panel['cases']) == 256 and sum(c['cross_room'] for c in panel['cases']) == 128,
                'Wrong held-out panel membership')


def verify_corpus(root, task, historical_path, expected_sha, recipe, cfg):
    verify_hash(historical_path, expected_sha)
    historical = read(historical_path)
    actual_path = root / task / 'dataset.json'
    actual = read(actual_path)
    role = 'source' if task == 'base' else 'target'
    require(historical['task'] == actual['task'] == task and
            historical['episodes'] == actual['episodes'] == cfg[f'{role}_demonstrations'],
            'Released training episode budget differs')
    for key in ('profile', 'train_namespace', 'same_room', 'cross_room', 'controls'):
        require(historical.get(key) == actual.get(key), f'Reconstructed {task} metadata differs: {key}')
    if task == 'waypoint':
        require(actual['source_adapter_sha256'] == historical['source_adapter_sha256']
                == recipe['teacher']['waypoint'] and actual['policy_episodes'] == 4096,
                'Wrong released Waypoint demonstration teacher')
    else:
        require(actual['rejected'] == historical['rejected'], 'Training rejection count changed')
    historical_rows = {row['shard']: row for row in historical['files']}
    actual_rows = {row['shard']: row for row in actual['files']}
    files = sorted((root / task / 'train').glob('*.h5'))
    require(len(files) == cfg[f'{role}_shards'] and
            {path.name for path in files} == historical_rows.keys() == actual_rows.keys(),
            'The training shard membership changed')
    exact = 0
    rows = []
    episodes = []
    cross_room = 0
    controls = 0
    for file in files:
        old, new = historical_rows[file.name], actual_rows[file.name]
        with h5py.File(file) as handle:
            count = len(handle)
            require(count == old['episodes'] == new['episodes'], 'Shard episode count differs')
            first = int(file.stem.rsplit('_', 1)[1]) * 32
            expected_groups = {f'episode_{index:06d}' for index in range(first, first + count)}
            require(set(handle) == expected_groups, 'Reconstructed training indices changed')
            rejected = shard_controls = 0
            for name in sorted(handle):
                episode = handle[name]
                require(bool(episode.attrs['success']) and
                        int(episode.attrs['sample_index']) == int(name.rsplit('_', 1)[1]),
                        'Invalid regenerated demonstration membership')
                rejected += int(episode.attrs['attempt'])
                cross_room += bool(episode.attrs['cross_room'])
                actions = episode['actions'][:]
                n = len(actions)
                require(0 < n <= 240 and actions.shape == (n, 5) and np.isfinite(actions).all(),
                        'Invalid original-format TwoRoom action targets')
                require(np.array_equal(actions[:, 2:], np.broadcast_to(
                    np.asarray((0., 0., -1.), actions.dtype), (n, 3))),
                    'The three unused Cube action entries changed')
                shard_controls += n
                require(episode['images'].shape == ((n + 7) // 8, 2, 3, 256, 256) and
                        episode['images'].dtype == np.uint8, 'Invalid RGB observation history')
                if task != 'base':
                    require(episode['own_images'].shape == episode['images'].shape and
                            episode['own_images'].dtype == np.uint8, 'Invalid marked RGB history')
                episodes.append((file.name, name))
            require(shard_controls == old['controls'] == new['controls'] and
                    rejected == old['rejected'] == new['rejected'],
                    f'Historical teacher action-count or retry-count differs for {file.name}')
            controls += shard_controls
        digest = sha256(file)
        require(digest == new['sha256'] and file.stat().st_size == new['bytes'],
                'Regenerated dataset manifest does not authenticate actual bytes')
        exact += digest == old['sha256']
        rows.append(dict(path=str(file.relative_to(root)), bytes=file.stat().st_size, sha256=digest))
    dataset = Episodes(root, task)
    require([(path.name, name) for path, name in dataset.items] == episodes and
            len(episodes) == historical['episodes'] and controls == historical['controls'] and
            cross_room == historical['cross_room'], 'Original training membership/counts changed')
    return dict(root=str(root), demonstrations=len(episodes), shard_count=len(rows), shards=rows,
                ordered_training_episodes=episodes, historical_manifest_sha256=expected_sha,
                reconstructed_manifest_sha256=sha256(actual_path),
                reconstruction_recipe_sha256=cfg['source_recipe_sha256'],
                original_training_index_membership_verified=True,
                historical_per_shard_counts_verified=True, historical_hdf5_matches=exact,
                exact_original_hdf5=exact == len(rows),
                exact_original_action_labels=exact == len(rows),
                historical_controls=controls, train_namespace=historical['train_namespace'],
                unmarked_and_marked_hdf5_links=0,
                observations='Release recipe reconstructed native paired RGB and action histories; actual shard bytes hashed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('target', 'source', 'combine'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--historical', type=Path)
    parser.add_argument('--recipe', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--released-skill', type=Path)
    parser.add_argument('--target-receipt', type=Path)
    parser.add_argument('--source-receipt', type=Path)
    args = parser.parse_args()
    cfg = read(args.config)
    require(cfg['domain'] == 'tworoom', 'Wrong study config')
    if args.mode == 'combine':
        receipt, source = read(args.target_receipt), read(args.source_receipt)
        require(receipt['source_data_free'] and 'source' not in receipt and
                receipt['target']['reconstruction_recipe_sha256'] == cfg['target_reconstruction_recipe_sha256'] and
                source['historical_manifest_sha256'] == cfg['source_manifest_sha256'],
                'Unexpected full expansion input provenance')
        receipt['target']['root'] = str(args.data)
        receipt.pop('source_data_free')
        receipt.pop('alignment_observations')
        receipt['source'] = source
        write_json(args.out, receipt)
        return
    recipe = verify_recipe(args.recipe, cfg)
    task = cfg['task'] if args.mode == 'target' else 'base'
    historical = read(args.historical)
    namespaces = {historical['train_namespace']}
    if task == 'waypoint':
        namespaces.add(5372001)  # Released scripted component.
    verify_panel(args.protocol, cfg, namespaces)
    role = 'target' if args.mode == 'target' else 'source'
    rows = verify_corpus(args.data, task, args.historical, cfg[f'{role}_manifest_sha256'], recipe, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if role == 'source':
        rows['replay_recipe_sha256'] = cfg['source_recipe_sha256']
        write_json(args.out, rows)
    else:
        verify_hash(args.base, cfg['base_sha256'])
        verify_hash(args.released_skill, cfg['released_skill_sha256'])
        comparator = torch.load(args.released_skill, map_location='cpu', weights_only=True)
        require(comparator['step'] == cfg['steps'] and comparator['info']['args']['batch'] == cfg['batch']
                and comparator['info']['args']['seed'] == cfg['seed'],
                'Target exposure does not match selected released checkpoint')
        receipt = dict(base_sha256=cfg['base_sha256'], released_skill_sha256=cfg['released_skill_sha256'],
                       protocol_sha256=cfg['protocol_sha256'], target=rows, training_only=True,
                       target_updates=cfg['steps'], target_batch=cfg['batch'], target_seed=cfg['seed'],
                       source_data_free=True, alignment_observations='target.images')
        write_json(args.out, receipt)
    print(f"Verified {task}: {rows['demonstrations']} demonstrations, "
          f"{rows['historical_hdf5_matches']}/{rows['shard_count']} historical HDF5 hashes.", flush=True)


if __name__ == '__main__':
    main()
