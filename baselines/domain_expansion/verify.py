"""Authenticate the required training splits against the released Cube experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

import h5py

from rgb_cube.benchmark import PROTOCOL, cases
from visual_cube16.dataset import Episodes

from .model import sha256


CONFIG = Path(__file__).with_name('cube_waypoint.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hash(path, expected):
    require(sha256(path) == expected, f'Unexpected SHA-256: {path}')


def digest_array(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def record_shards(paths, root):
    return [{'path': str(path.relative_to(root)), 'bytes': path.stat().st_size,
             'sha256': sha256(path)} for path in sorted(paths)]


def seed_from(path):
    match = re.search(r'(\d+)\.h5$', Path(path).name)
    if match is None:
        raise ValueError(f'Cannot identify the original reset: {path}')
    return int(match.group(1))


def verify_target(manifest_path, root, config, heldout):
    verify_hash(manifest_path, config['target_manifest_sha256'])
    manifest = json.loads(manifest_path.read_text())
    task = config['task']
    require(manifest['skill'] == task and manifest['training_only'] and not manifest['held_test_used'],
            'Target manifest must describe the original training-only task')
    original_shards = {Path(row['shard']).name: row['shard_sha256'] for row in manifest['shards'] if row['shard']}
    dataset = Episodes(root, task)
    shards = record_shards((root / task / 'train').glob('*.h5'), root)
    actual_shards = {Path(row['path']).name: row['sha256'] for row in shards}
    require(actual_shards == original_shards and len(shards) == config['target_shards'],
            'Target HDF5 shard bytes differ from the released training manifest')
    expected = {(Path(row['shard']).name, row['episode']) for row in manifest['episodes']}
    actual = {(path.name, name) for path, name in dataset.items}
    require(expected == actual and len(dataset) == config['target_demonstrations'],
            'Target demonstration identity or split membership differs')
    seeds = sorted({seed_from(row['source_shard']) for row in manifest['episodes']})
    require(not (set(seeds) & heldout), 'Target train/test reset overlap')
    return dict(root=str(root), demonstrations=len(dataset), shard_count=len(shards), shards=shards,
                reset_seeds=seeds, ordered_training_episodes=[(path.name, name) for path, name in dataset.items],
                historical_manifest_sha256=config['target_manifest_sha256'], exact_original_hdf5=True)


def verify_source(recipe, root, config, heldout, original_corpus=None):
    verify_hash(recipe, config['source_recipe_sha256'])
    historical = None
    if original_corpus is not None:
        verify_hash(original_corpus, config['original_source_corpus_sha256'])
        historical = {row['file']: row['sha256'] for row in json.loads(original_corpus.read_text())['files']}
    dataset = Episodes(root, 'base')
    metadata = {}
    with tarfile.open(recipe, 'r|gz') as archive:
        for member in archive:
            if member.name.startswith('metadata/base/train/') and member.name.endswith('.json'):
                source = json.load(archive.extractfile(member))
                metadata[Path(source['source_relative']).name] = source
    shards = record_shards((root / 'base' / 'train').glob('*.h5'), root)
    shard_names = {Path(row['path']).name for row in shards}
    require(shard_names == set(metadata) and len(shards) == config['source_shards'],
            'Source replay contains different training shards')
    if historical is not None:
        require({Path(row['path']).name: row['sha256'] for row in shards} == historical,
                'Source HDF5 bytes differ from the archived original rendered corpus')
    checked_actions = first = last = 0
    expected_membership = set()
    seeds = set()
    for row in shards:
        path = root / row['path']
        source = metadata[path.name]
        seeds.add(source['root_attrs']['seed'])
        original = {record['group']: record for record in source['episodes']}
        with h5py.File(path) as file:
            require(set(file) == set(original), f'Source shard group mismatch: {path}')
            for name, record in original.items():
                episode = file[name]
                success = bool(episode.attrs['success'])
                require(success == bool(record['attrs']['success']), f'Source split mismatch: {path}/{name}')
                if success:
                    expected_membership.add((path.name, name))
                actions = episode['actions'][:]
                require(digest_array(actions) == record['actions']['array_sha256'],
                        f'Source action mismatch: {path}/{name}')
                images = episode['images']
                rgb = record['RGB']['images']
                require(tuple(images.shape) == tuple(rgb['shape']), f'Source image alignment mismatch: {path}/{name}')
                first += digest_array(images[0]) == rgb['first_frame_sha256']
                last += digest_array(images[-1]) == rgb['last_frame_sha256']
                checked_actions += 1
    require(not (seeds & heldout), 'Source train/test reset overlap')
    actual = {(path.name, name) for path, name in dataset.items}
    require(actual == expected_membership and len(dataset) == config['source_demonstrations'],
            'Source demonstration membership differs from the original Base training split')
    return dict(root=str(root), demonstrations=len(dataset), shard_count=len(shards), shards=shards,
                ordered_training_episodes=[(path.name, name) for path, name in dataset.items],
                reset_seeds=sorted(seeds), action_episodes_verified=checked_actions,
                collection_first_frame_matches=first, collection_last_frame_matches=last,
                replay_recipe_sha256=config['source_recipe_sha256'], exact_original_hdf5=historical is not None,
                original_training_corpus_sha256=config['original_source_corpus_sha256'],
                observations='original rendered shards' if historical is not None else
                'native replay of original source scenes and exact recorded controls; historical full RGB bytes unverified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    for option in ('base', 'released-skill', 'target-manifest', 'target-data', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--source-data-free', action='store_true')
    parser.add_argument('--source-recipe', type=Path)
    parser.add_argument('--source-data', type=Path)
    parser.add_argument('--original-source-corpus', type=Path,
                        help='Original Base CORPUS.json to require exact rendered HDF5 hashes')
    args = parser.parse_args()
    if args.source_data_free:
        if args.source_recipe or args.source_data or args.original_source_corpus:
            parser.error('The source-data-free variant takes only the Waypoint corpus.')
    elif args.source_recipe is None or args.source_data is None:
        parser.error('The full baseline requires --source-recipe and --source-data.')
    cfg = json.loads(args.config.read_text())
    verify_hash(args.base, cfg['base_sha256'])
    verify_hash(args.released_skill, cfg['released_skill_sha256'])
    verify_hash(PROTOCOL, cfg['protocol_sha256'])
    protocol = cases()
    heldout = {seed for row in protocol['cases'].values() for seed in row['reset_seeds']}
    target = verify_target(args.target_manifest, args.target_data.resolve(), cfg, heldout)
    print(f"Verified exact target HDF5: {target['demonstrations']} episodes in {target['shard_count']} shards", flush=True)
    receipt = dict(base_sha256=cfg['base_sha256'], released_skill_sha256=cfg['released_skill_sha256'],
                   protocol_sha256=cfg['protocol_sha256'], target=target, training_only=True,
                   target_updates=cfg['steps'], target_batch=cfg['batch'], target_seed=cfg['seed'])
    if args.source_data_free:
        receipt['source_data_free'] = True
        receipt['alignment_observations'] = 'target.images'
    else:
        source = verify_source(args.source_recipe, args.source_data.resolve(), cfg, heldout, args.original_source_corpus)
        receipt['source'] = source
        print(f"Verified original source membership and actions: {source['demonstrations']} episodes", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staged = args.out.with_suffix('.writing')
    staged.write_text(json.dumps(receipt, indent=2) + '\n')
    staged.replace(args.out)
    print(f"Receipt: {args.out}", flush=True)


if __name__ == '__main__':
    main()
