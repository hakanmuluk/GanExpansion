"""Physically verified RGB training pairs with opposing T-shape wrist turns."""

import json
from pathlib import Path

import numpy as np
import torch

from .extend_adapters import sha256


class TurnPairs(torch.utils.data.Dataset):
    def __init__(self, root, pose_root=None):
        root = Path(root)
        self.manifest = root / 'CORPUS_READY.json'
        protocol = json.loads(self.manifest.read_text())
        if (not protocol['complete'] or not protocol['training_only'] or protocol['held_test_used']
                or protocol['task'] != 'tshape'):
            raise ValueError('Use the independent T-shape training pairs')
        self.history_chunks = int(protocol.get('history_chunks', 0))
        if self.history_chunks and not 2 <= self.history_chunks <= 12:
            raise ValueError('Unexpected T-shape history length')
        self.pose_manifest = Path(pose_root) / 'POSE_READY.json' if pose_root else None
        poses = None
        if self.pose_manifest is not None:
            poses = json.loads(self.pose_manifest.read_text())
            if (not self.history_chunks or not poses['complete'] or not poses['training_only']
                    or poses['held_test_used'] or poses['pair_manifest_sha256'] != sha256(self.manifest)
                    or len(poses['target_names']) != 7 or poses['shards'].keys() != protocol['shards'].keys()):
                raise ValueError('Relative pose supervision must match this verified training history')
        self.items = []
        seeds = set()
        for name, entry in protocol['shards'].items():
            shard = root / name
            metadata = json.loads((shard / 'CORPUS.json').read_text())
            package = shard / 'rgb_and_teacher_yaw.npz'
            if (not metadata['complete'] or not metadata['training_only'] or metadata['held_test_used']
                    or not metadata['single_sample_rgb'] or not metadata['same_arm_and_cube_center']
                    or metadata.get('history_chunks', 0) != self.history_chunks
                    or metadata['sha256'] != entry['sha256'] or sha256(package) != entry['sha256']):
                raise ValueError(f'Invalid paired RGB supervision in {shard}')
            with np.load(package, allow_pickle=False) as archive:
                frame = archive['frames']
                yaw = archive['yaw']
                actions = archive['actions'] if self.history_chunks else None
                scene_order = archive['seeds']
                scene_ids = set(scene_order.tolist())
            count = entry['accepted']
            time = (self.history_chunks,) if self.history_chunks else ()
            if (len(scene_ids) != count or seeds & scene_ids or frame.shape != (count, 2, *time, 2, 3, 256, 256)
                    or frame.dtype != np.uint8 or yaw.shape != (count, 2, 8)
                    or not np.isfinite(yaw).all() or not (yaw.mean(-1).prod(-1) < 0).all()):
                raise ValueError(f'Unexpected pair shapes or yaw targets in {shard}')
            if actions is not None and (actions.shape != (count, 2, self.history_chunks, 8, 5)
                                        or not np.isfinite(actions).all()
                                        or not np.array_equal(yaw, actions[:, :, 0, :, 3])):
                raise ValueError(f'Invalid causal action history in {shard}')
            seeds.update(scene_ids)
            if actions is None:
                self.items.extend(zip(torch.from_numpy(frame), torch.from_numpy(yaw)))
            elif poses is not None:
                pose_entry = poses['shards'][name]
                pose_labels = self.pose_manifest.parent / f'{name}.npz'
                if (sha256(pose_labels) != pose_entry['sha256'] or pose_entry['source_sha256'] != entry['sha256']
                        or pose_entry['episodes'] != count):
                    raise ValueError(f'Invalid relative-pose labels in {shard}')
                with np.load(pose_labels, allow_pickle=False) as archive:
                    pose = archive['pose']
                    if (pose.shape != (count, 2, self.history_chunks, 7) or not np.isfinite(pose).all()
                            or not np.array_equal(archive['seeds'], scene_order)):
                        raise ValueError(f'Misaligned relative-pose labels in {shard}')
                self.items.extend(zip(torch.from_numpy(frame), torch.from_numpy(yaw),
                                      torch.from_numpy(actions), torch.from_numpy(pose)))
            else:
                self.items.extend(zip(torch.from_numpy(frame), torch.from_numpy(yaw), torch.from_numpy(actions)))
        if len(self.items) != protocol['accepted'] or not self.items:
            raise ValueError('Missing verified turn pairs')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        rgb, yaw, *history = self.items[index]
        sample = {'rgb': rgb, 'yaw': yaw}
        if history:
            sample['actions'] = history[0]
        if len(history) == 2:
            sample['pose'] = history[1]
        return sample
