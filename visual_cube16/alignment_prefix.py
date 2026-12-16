"""Training-only action coverage for physically valid T-shape alignments."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .extend_adapters import sha256


class AlignmentPrefixes(torch.utils.data.Dataset):
    def __init__(self, root, chunks=1, pose_labels=None):
        root = Path(root)
        self.chunks = chunks
        self.manifest = root / 'CORPUS.json'
        info = json.loads(self.manifest.read_text())
        if (not info['complete'] or not info['training_only'] or info['held_test_used'] or
                not info['single_sample_rgb'] or info['task'] != 'tshape' or info['latent_labels_present']):
            raise ValueError('Use the verified, unlabelled training corpus')
        pose_targets = None
        if pose_labels is not None:
            labels = json.loads(Path(pose_labels).read_text())
            if (not labels['complete'] or not labels['training_only'] or labels['held_test_used'] or
                    labels['task'] != 'tshape' or labels['corpus_sha256'] != sha256(self.manifest) or
                    chunks <= 1 or labels['chunks'] != chunks):
                raise ValueError('Relative pose labels must match the verified RGB and action histories')
            pose_targets = labels['targets']
        self.examples = []
        for row in info['files']:
            if row['episodes'] != 3:
                continue
            path = root / 'data/tshape/train' / f"{row['seed']}.h5"
            if sha256(path) != row['sha256']:
                raise ValueError(f'Alignment data changed at {path}')
            with h5py.File(path) as store:
                initial, targets = None, []
                for group in store.values():
                    rgb = group['images'][0]
                    actions = group['actions'][:8 * chunks]
                    if (not group.attrs['success'] or rgb.shape != (2, 3, 256, 256) or rgb.dtype != np.uint8 or
                            actions.shape != (8 * chunks, 5) or not np.isfinite(actions).all()):
                        raise ValueError(f'Invalid initial RGB/action pair at {path}')
                    if initial is None:
                        initial = rgb
                    elif not np.array_equal(rgb, initial):
                        raise ValueError(f'Alignment choices did not start on the same frame at {path}')
                    targets.append(actions)
            if hashlib.sha256(initial.tobytes()).hexdigest() != row['initial_rgb_sha256']:
                raise ValueError(f'Initial RGB fingerprint changed at {path}')
            images = torch.from_numpy(initial[None]) if chunks == 1 else path
            pose = None
            if pose_targets is not None:
                evidence = pose_targets[str(row['seed'])]
                pose = torch.tensor(evidence['pose'], dtype=torch.float32)
                if (evidence['source_sha256'] != row['sha256'] or pose.shape != (3, chunks, 7) or
                        not torch.isfinite(pose).all()):
                    raise ValueError(f'Invalid pose supervision for {path}')
            self.examples.append((images, torch.from_numpy(np.stack(targets)), pose))
        if not self.examples:
            raise ValueError('No reset has three verified choices')

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        rgb, actions, pose = self.examples[index]
        if self.chunks > 1:
            with h5py.File(rgb) as store:
                frames = np.stack([group['images'][:self.chunks] for group in store.values()])
            rgb = torch.from_numpy(frames)
            actions = actions.reshape(len(actions), self.chunks, 8, 5)
        item = dict(images=rgb, actions=actions)
        if pose is not None:
            item['pose'] = pose
        return item


def prior_alignment_loss(model, images, target, rng, draws=8):
    """Match prior-generated controls to the set of valid first-step chunks."""
    with torch.no_grad():
        visual, _ = model.base_vision(images)
    context, _ = model.vision(images)
    code = torch.randn((len(images), draws, 16), generator=rng, device=images.device)
    generated, logits = model.actor(visual.expand(-1, draws, -1), torch.zeros_like(code), code,
                                    context.expand(-1, draws, -1), return_logits=True)
    controls = generated[..., :8, :4][:, :, None]
    labels = target[..., :4][:, None]
    difference = controls - labels
    translation_and_yaw = F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction='none', beta=.15)
    gripper = logits[..., :8, 4][:, :, None]
    valid_gripper = torch.where(target[..., 4][:, None] >= 0., 1., -1.)
    distance = translation_and_yaw.mean(dim=(-1, -2)) + .15 * F.softplus(-gripper * valid_gripper).mean(dim=-1)
    support = distance.min(dim=2).values.mean()
    coverage = distance.min(dim=1).values.mean()
    return support + .35 * coverage


def prior_alignment_history_loss(model, images, target, rng, draws=8, *, return_context=False):
    """Choose one code per candidate history across all of its replans."""
    batch, branches, history = images.shape[:3]
    observations = images.flatten(0, 1)
    with torch.no_grad():
        visual, _ = model.base_vision(observations)
    context, _ = model.vision(observations)
    context = context.reshape(batch, branches, history, -1)
    visual = visual.reshape(batch, branches, history, -1)[:, :, None].expand(-1, -1, draws, -1, -1)
    expanded_context = context[:, :, None].expand(-1, -1, draws, -1, -1)
    codes = torch.randn((batch, draws, 16), generator=rng, device=images.device)
    codes = codes[:, None, :, None].expand(-1, branches, -1, history, -1)
    generated, logits = model.actor(visual, torch.zeros_like(codes), codes, expanded_context, return_logits=True)
    target = target[:, :, None]
    error = generated[..., :8, :4] - target[..., :4]
    motion = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none', beta=.15).mean(dim=(-1, -2, -3))
    sign = torch.where(target[..., 4] >= 0., 1., -1.)
    gripper = F.softplus(-logits[..., :8, 4] * sign).mean(dim=(-1, -2))
    distance = motion + .15 * gripper
    loss = distance.min(dim=1).values.mean() + .35 * distance.min(dim=2).values.mean()
    return (loss, context) if return_context else loss
