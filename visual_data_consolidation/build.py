"""Build a versioned skill dataset from audited RGB teacher and recovery data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def sha256(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(file, value):
    file.write_text(json.dumps(value, indent=2) + '\n')


def source_receipt(source):
    receipt = Path(source['receipt'])
    data = json.loads(receipt.read_text())
    if data.get('held_test_used') or data.get('training_only') is False or data.get('complete') is False:
        raise ValueError(f'Invalid training receipt {receipt}')
    return {'name': source['name'], 'receipt': str(receipt), 'receipt_sha256': sha256(receipt),
            'role': source['role']}


def episode_content(group, shape, action_dim, partition):
    actions = group['actions'][:]
    start = int(group.attrs.get('supervise_from', 0))
    end = int(group.attrs.get('supervise_until', len(actions)))
    if (not 0 < len(actions) <= 240 or actions.shape != (len(actions), action_dim)
            or actions.dtype != np.float32 or not np.isfinite(actions).all()
            or np.max(np.abs(actions)) > 1.001):
        raise ValueError(f'Invalid action data {group.file.filename}:{group.name}')
    if partition == 'teacher' and (start != 0 or end != len(actions)):
        raise ValueError(f'A sliced recovery cannot be a full teacher target {group.file.filename}:{group.name}')
    if partition == 'recovery' and (not 0 <= start < end <= len(actions) or start % 8
            or 'private_z' not in group or group['private_z'].shape != (16,)
            or not np.isfinite(group['private_z'][:]).all()
            or (start == 0 and not (group.attrs.get('verified_policy_replay')
                                   or group.attrs.get('verified_teacher_from_reset')))):
        raise ValueError(f'Invalid recovery target {group.file.filename}:{group.name}')
    fingerprint = hashlib.sha256()
    fingerprint.update(actions.tobytes())
    fingerprint.update(np.asarray([start, end], dtype='<i8').tobytes())
    for field in ('images', 'own_images'):
        images = group[field]
        if images.shape != ((len(actions) + 7) // 8, *shape) or images.dtype != np.uint8:
            raise ValueError(f'Unexpected RGB layout {group.file.filename}:{group.name}:{field}')
        fingerprint.update(images[0].tobytes())
    if partition == 'recovery':
        fingerprint.update(group['private_z'][:].tobytes())
    return start, end, fingerprint.hexdigest()


def build(spec_file, destination):
    spec = json.loads(spec_file.read_text())
    skill = spec['skill']
    shape = tuple(spec['image_shape'])
    action_dim = spec['action_dim']
    staging = destination.with_name(destination.name + '.staging')
    if destination.exists():
        raise FileExistsError(destination)
    staging.mkdir(parents=True)
    receipts, shards, episodes = [], [], []
    partitions, seen = Counter(), set()
    for index, source in enumerate(spec['sources']):
        partition = source['role']
        if partition not in ('teacher', 'recovery'):
            raise ValueError(partition)
        receipt = source_receipt(source)
        folder = Path(source['directory'])
        paths = [p for p in sorted(folder.glob('*.h5')) if '.writing.' not in p.name]
        if not paths:
            raise FileNotFoundError(f'No HDF5 shards in {folder}')
        expected = source.get('expected_file_count')
        if expected is not None and len(paths) != expected:
            raise ValueError(f'{folder} contains {len(paths)} shards, expected {expected}')
        excludes = set()
        exclusion = folder.parent / 'EXCLUDE.json'
        if exclusion.exists():
            excludes = {tuple(entry) for entry in json.loads(exclusion.read_text())['excluded']}
            receipt['exclusions_sha256'] = sha256(exclusion)
        counts = Counter()
        for path in paths:
            target = Path(partition) / skill / 'train' / f'{index:02d}_{path.name}'
            checksum = sha256(path)
            target_path = staging / target
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(path, 'r') as original, h5py.File(target_path, 'x') as output:
                if tuple(original.attrs.get('alternate_skill_camera', ())) or original.attrs.get('goal_marker_only', False):
                    raise ValueError(f'Unexpected RGB presentation in {path}')
                for key, record in original.items():
                    if (path.name, key) in excludes or not record.attrs['success']:
                        counts['excluded_or_unsuccessful'] += 1
                        continue
                    start, end, signature = episode_content(record, shape, action_dim, partition)
                    if signature in seen:
                        counts['duplicates'] += 1
                        continue
                    seen.add(signature)
                    stored = output.create_group(key)
                    stored.attrs['success'] = True
                    for field in ('images', 'own_images', 'actions'):
                        if field == 'own_images' and record[field].id == record['images'].id:
                            stored[field] = stored['images']
                        else:
                            original.copy(record[field], stored, name=field)
                    if partition == 'recovery':
                        for attr in ('supervise_from', 'supervise_until', 'verified_policy_replay',
                                     'verified_teacher_from_reset', 'lift_control'):
                            if attr in record.attrs:
                                stored.attrs[attr] = record.attrs[attr]
                        original.copy(record['private_z'], stored, name='private_z')
                    partitions[partition] += 1
                    counts['accepted'] += 1
                    episodes.append(dict(shard=str(target), episode=key, source=index, source_shard=path.name,
                                         fingerprint=signature, supervise_from=start, supervise_until=end))
                empty = len(output) == 0
            if empty:
                target_path.unlink()
            shards.append(dict(source=index, source_file=path.name, source_sha256=checksum,
                               shard=None if empty else str(target),
                               shard_sha256=None if empty else sha256(target_path)))
        receipt.update(directory=str(folder), file_count=len(paths), counts=dict(counts))
        receipts.append(receipt)
        print(source['name'], dict(counts), flush=True)
    if not partitions['teacher'] or sum(partitions.values()) != len(episodes):
        raise ValueError('A unified corpus needs verified teacher demonstrations and a complete episode index')
    write_json(staging / 'MANIFEST.json', dict(version=spec.get('version', 1), domain=spec['domain'], skill=skill, training_only=True,
              held_test_used=False, policy_inputs='RGB only', image_shape=list(shape), action_dim=action_dim,
              training_partitions=dict(partitions), deduplication='initial unmarked and skill RGB, exact action sequence and supervised interval; recorded code for recoveries',
              sources=receipts, shards=shards, episodes=episodes, spec_sha256=sha256(spec_file)))
    staging.rename(destination)
    print('DATASET_READY', skill, dict(partitions), sha256(destination / 'MANIFEST.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('specification', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    build(args.specification, args.destination)


if __name__ == '__main__':
    main()
