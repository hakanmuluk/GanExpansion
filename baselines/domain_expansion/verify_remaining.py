"""Authenticate native reconstructions of the three released Cube skill datasets."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from rgb_cube.benchmark import PROTOCOL, cases
from visual_cube16.dataset import Episodes
from visual_data_consolidation.build import episode_content

from .model import sha256
from .train import read, write_json
from .verify import record_shards, require, seed_from, verify_hash


def verify_target_recipe(path, config):
    verify_hash(path, config['target_replay_recipe_sha256'])
    with tarfile.open(path) as archive:
        data = archive.extractfile('historical_manifest.json').read()
    require(hashlib.sha256(data).hexdigest() == config['target_manifest_sha256'],
            'The archived historical skill manifest changed')
    return json.loads(data)


@contextmanager
def archived_actions(recipe, task):
    with TemporaryDirectory(prefix='cube_exact_controls_') as temporary:
        root = Path(temporary)
        with tarfile.open(recipe) as archive:
            if task != 'pushbox':
                archive.extract('actions.h5', root, filter='data')
            else:
                for name in ('training_replay_480.tar.gz', 'push_terminal_precision_trajectories.tar.gz'):
                    archive.extract(name, root, filter='data')
        if task != 'pushbox':
            with h5py.File(root / 'actions.h5') as original:
                def action(entry):
                    return original[entry['shard']][entry['episode']]['actions'][:]
                yield action
            return
        trace_root, precision_root = root / 'native', root / 'precision'
        for name, destination in (('training_replay_480.tar.gz', trace_root),
                                  ('push_terminal_precision_trajectories.tar.gz', precision_root)):
            destination.mkdir()
            with tarfile.open(root / name) as archive:
                archive.extractall(destination, filter='data')
        metadata = json.loads((precision_root / 'RESULT.json').read_text())
        require(metadata['complete'] and not metadata['held_test_used'] and
                metadata['precision_demonstrations'] == 1779, 'Wrong original PushBox precision controls')
        scenes = {row['seed']: row for row in json.loads((precision_root / 'RECORDS.json').read_text())}
        require(set(scenes) == set(range(8501001, 8501481)), 'PushBox reset membership changed')
        checked = set()
        def action(entry):
            seed, name = seed_from(entry['source_shard']), entry['episode']
            scene = scenes[seed]
            trace = trace_root / 'replay' / 'pushbox' / f'{seed}.replay.h5'
            updates = precision_root / 'actions' / scene['action_file']
            if seed not in checked:
                verify_hash(trace, scene['native_trace_sha256'])
                verify_hash(updates, scene['action_file_sha256'])
                checked.add(seed)
            replacements = {row['group']: row['replacement'] for row in scene['episodes'] if 'replacement' in row}
            if name in replacements:
                with h5py.File(updates) as file:
                    require(file.attrs['source_native_trace_sha256'] == scene['native_trace_sha256'],
                            'PushBox correction has the wrong source trace')
                    a = file[name]['actions'][:]
                require(hashlib.sha256(a.tobytes()).hexdigest() == replacements[name]['new_action_sha256'],
                        'PushBox correction action bytes changed')
                return a
            with h5py.File(trace) as file:
                stored = file['episodes'][name]['actions']
                return stored[:]
        yield action


def verify_target(directory, recipe, cfg):
    task = cfg['task']
    historical = verify_target_recipe(recipe, cfg)
    rendered_path = directory / 'MANIFEST.json'
    rendered = read(rendered_path)
    require(historical['skill'] == rendered['skill'] == task and
            historical['training_only'] and rendered['training_only'] and
            not historical['held_test_used'] and not rendered['held_test_used'],
            'Only the released training-only target corpus is allowed')
    originals = {(r['shard'], r['episode']): r for r in historical['episodes']}
    actual_entries = {(r['shard'], r['episode']): r for r in rendered['episodes']}
    require(len(originals) == cfg['target_demonstrations'] == len(actual_entries) and
            originals.keys() == actual_entries.keys(), 'The selected training episodes changed')
    for key, row in originals.items():
        actual = actual_entries[key]
        require(all(actual[field] == row[field] for field in
                    ('source', 'source_shard', 'supervise_from', 'supervise_until')),
                f'Original episode provenance changed: {key}')
    original_shards = {row['shard']: row['shard_sha256'] for row in historical['shards'] if row['shard']}
    rendered_shards = {row['shard']: row['shard_sha256'] for row in rendered['shards'] if row['shard']}
    require(len(original_shards) == cfg['target_shards'] == len(rendered_shards) and
            original_shards.keys() == rendered_shards.keys(), 'The selected target shard membership changed')
    root = directory / 'teacher'
    files = sorted((root / task / 'train').glob('*.h5'))
    actual = record_shards(files, root)
    actual_digests = {str((root / row['path']).relative_to(directory)): row['sha256'] for row in actual}
    require(actual_digests == rendered_shards, 'Rendered target bytes changed after reconstruction')
    expected = {(Path(key[0]).name, key[1]) for key in originals}
    dataset = Episodes(root, task)
    require([(path.name, name) for path, name in dataset.items] == sorted(expected),
            'The original sorted training order or membership differs')
    seeds = {seed_from(row['source_shard']) for row in originals.values()}
    heldout = {seed for case in cases()['cases'].values() for seed in case['reset_seeds']}
    require(not seeds & heldout, 'Target reset overlap with the held-out panel')
    by_shard = defaultdict(list)
    for key, row in originals.items():
        by_shard[key[0]].append(row)
    exact_fingerprints = exact_shards = 0
    identical_pair_episodes = 0
    checked = 0
    mismatch_examples = []
    with archived_actions(recipe, task) as reference:
        for path, rows in sorted(by_shard.items()):
            exact_shards += actual_digests[path] == original_shards[path]
            with h5py.File(directory / path) as file:
                for row in rows:
                    group = file[row['episode']]
                    require(np.array_equal(group['actions'][:], reference(row)),
                            f'Original target action sequence changed: {path}/{row["episode"]}')
                    begin, end, fp = episode_content(group, tuple(historical['image_shape']),
                                                      historical['action_dim'], 'teacher')
                    require((begin, end) == (row['supervise_from'], row['supervise_until']),
                            'The original action-supervision interval changed')
                    require(fp == actual_entries[path, row['episode']]['fingerprint'],
                            'Rendered metadata does not authenticate its current pixels and actions')
                    matches = fp == row['fingerprint']
                    exact_fingerprints += matches
                    if not matches:
                        mismatch_examples.append([path, row['episode']])
                    identical_pair_episodes += group['images'].id == group['own_images'].id
                    checked += 1
            if len(by_shard) > 100 and checked % 1000 < len(rows):
                print(f'Verified {task} controls and initial-frame fingerprints: {checked}/{len(originals)}', flush=True)
    return dict(root=str(root), demonstrations=len(dataset), shard_count=len(actual), shards=actual,
                reset_seeds=sorted(seeds), ordered_training_episodes=[(path.name, name) for path, name in dataset.items],
                historical_manifest_sha256=cfg['target_manifest_sha256'],
                rendered_manifest_sha256=sha256(rendered_path),
                target_recipe_sha256=cfg['target_replay_recipe_sha256'],
                exact_original_hdf5=exact_shards == len(actual),
                historical_hdf5_matches=exact_shards,
                exact_original_action_labels=True, original_action_episodes_verified=checked,
                exact_original_episode_membership=True,
                historical_initial_rgb_and_action_fingerprint_matches=exact_fingerprints,
                historical_fingerprint_scope='full expert actions and supervision interval, first frame of both RGB streams',
                historical_fingerprint_mismatches=mismatch_examples,
                unmarked_and_marked_hdf5_links=identical_pair_episodes,
                observations='Native replay of the original selected training episodes; all rendered shards hashed for this run')


def target_main(args, cfg):
    verify_hash(args.base, cfg['base_sha256'])
    verify_hash(args.released_skill,cfg['released_skill_sha256'])
    verify_hash(PROTOCOL,cfg['protocol_sha256'])
    comparator = torch.load(args.released_skill, weights_only=True, map_location='cpu')
    require(comparator['step'] == cfg['steps'] and comparator['task'] == cfg['task'],
            'Target training budget must match the released target skill checkpoint')
    target = verify_target(args.target, args.target_recipe, cfg)
    receipt = dict(base_sha256=cfg['base_sha256'], released_skill_sha256=cfg['released_skill_sha256'],
                   protocol_sha256=cfg['protocol_sha256'], target=target, training_only=True,
                   target_updates=cfg['steps'], target_batch=cfg['batch'], target_seed=cfg['seed'],
                   source_data_free=True, alignment_observations='target.images')
    write_json(args.out,receipt)
    print(f"Verified {target['demonstrations']} original demonstrations and controls, "
          f"{target['historical_initial_rgb_and_action_fingerprint_matches']} historical fingerprints, "
          f"{target['historical_hdf5_matches']} original HDF5 bytes.", flush=True)


def source_main(args,cfg):
    verify_hash(args.prior_receipt,cfg['source_training_receipt_sha256'])
    old=read(args.prior_receipt)
    verify_hash(args.source_recipe,cfg['source_recipe_sha256'])
    root=args.source.resolve()
    actual=record_shards((root/'base'/'train').glob('*.h5'),root)
    require(actual == old['source']['shards'] and len(actual)==cfg['source_shards'],
            'Rendered Base replay differs from the exact previous full run')
    dataset=Episodes(root,'base')
    require([[path.name,name] for path,name in dataset.items] == old['source']['ordered_training_episodes'],
            'Base training membership has changed')
    source=dict(old['source'],root=str(root),prior_training_receipt_sha256=cfg['source_training_receipt_sha256'])
    write_json(args.out, source)
    print(f"Verified the exact prior full-baseline Base replay: {len(dataset)} demonstrations.",flush=True)


def combine_main(args,cfg):
    receipt=read(args.target_receipt)
    source=read(args.source_receipt)
    require(receipt['source_data_free'] is True and 'source' not in receipt and
            receipt['target']['target_recipe_sha256']==cfg['target_replay_recipe_sha256'] and
            source['prior_training_receipt_sha256']==cfg['source_training_receipt_sha256'],
            'Unexpected full expansion input identities')
    require(receipt['target_updates']==cfg['steps'] and receipt['target_batch']==cfg['batch'] and
            receipt['target_seed']==cfg['seed'], 'Target exposure changed')
    receipt['target']['root']=str((args.target.resolve()/'teacher'))
    receipt.pop('source_data_free')
    receipt.pop('alignment_observations')
    receipt['source']=source
    write_json(args.out,receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command,options in (
        ('target',('base','released-skill','target','target-recipe')),
        ('source',('prior-receipt','source-recipe','source')),
        ('combine',('target-receipt','source-receipt','target')),
    ):
        child=sub.add_parser(command)
        for option in ('config','out',*options):
            child.add_argument('--'+option,type=Path,required=True)
    args=parser.parse_args()
    cfg=read(args.config)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    {'target':target_main,'source':source_main,'combine':combine_main}[args.command](args,cfg)


if __name__=='__main__':
    main()
