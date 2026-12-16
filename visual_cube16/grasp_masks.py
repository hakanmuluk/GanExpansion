"""Train the skill CNN to localize the gripper and the two parts of a T-shape."""

import json
from pathlib import Path

import numpy as np
import torch

from .extend_adapters import sha256


class GraspMaskFrames(torch.utils.data.Dataset):
    def __init__(self, root, heading_labels=None):
        self.root = Path(root)
        self.manifest = self.root / 'MASKS.json'
        info = json.loads(self.manifest.read_text())
        if (not info['complete'] or info['held_test_used'] or not info['training_only'] or
                not info['single_sample_rgb'] or info['task'] != 'tshape' or info['max_rgb_error'] > 1):
            raise ValueError('Use native training-only T-shape masks with verified RGB parity')
        self.parts = tuple(info.get('parts', ('stem', 'crossbar', 'gripper')))
        if self.parts not in (('stem', 'crossbar', 'gripper'), ('stem', 'crossbar', 'left_finger', 'right_finger')):
            raise ValueError('Unknown T-shape mask parts')
        self.headings = None
        if heading_labels is not None:
            data = json.loads(heading_labels.read_text())
            if (not data['complete'] or not data['training_only'] or data['held_test_used']
                    or data['mask_manifest_sha256'] != sha256(self.manifest)):
                raise ValueError('Use heading labels from the exact native training-mask histories')
            self.headings = data['headings']
        self.samples = []
        for entry in info['files']:
            path = self.root / f"{entry['seed']}.npz"
            if sha256(path) != entry['sha256']:
                raise ValueError(f'Training masks changed at {path}')
            if self.headings is not None and len(self.headings[path.stem]) != entry['frames']:
                raise ValueError(f'Heading label count changed at {path}')
            self.samples.extend((path, idx) for idx in range(entry['frames']))
        if len(self.samples) != info['frames'] or not self.samples:
            raise ValueError('Invalid T-shape mask frame counts')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, view = self.samples[index]
        with np.load(path, allow_pickle=False) as data:
            sample = {'rgb': torch.from_numpy(data['rgb'][view]), 'masks': torch.from_numpy(data['masks'][view])}
        if self.headings is not None:
            sample['headings'] = torch.tensor(self.headings[path.stem][view], dtype=torch.float32)
        return sample
