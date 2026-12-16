"""Action supervision for two visible cues at the same verified simulator state."""

from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .extend_adapters import sha256


class RoutePairs:
    def __init__(self, root, task, teacher):
        self.root = Path(root)
        source = self.root / 'MANIFEST.json'
        manifest = json.loads(source.read_text())
        if (manifest['skill'] != task or not manifest['training_only'] or manifest['held_test_used']
                or (self.root / 'teacher').resolve() != Path(teacher).resolve()):
            raise ValueError('Route pairs must belong to the exact RGB training dataset')
        self.manifest_sha256 = sha256(source)
        groups = defaultdict(set)
        for row in manifest['episodes']:
            if row['shard'].startswith('teacher/'):
                groups[row['source'], row['source_shard'], row['shard']].add(row['episode'])
        self.items = []
        for index, entry in enumerate(manifest['sources']):
            if not entry['name'].startswith('mirrored'):
                continue
            path = Path(entry['receipt'])
            metadata = json.loads(path.read_text())
            if (sha256(path) != entry['receipt_sha256'] or not metadata['complete']
                    or not metadata['training_only'] or metadata['held_test_used']
                    or metadata['source'] != 'mirrored'):
                raise ValueError(f'Invalid mirrored training receipt {path}')
            by_name = {f"{row['seed']}.h5": row['evidence'] for row in metadata['files']}
            for (source_index, name, file), names in groups.items():
                if source_index != index:
                    continue
                for pair, event in enumerate(by_name[name]):
                    members = [f'{pair}_0', f'{pair}_1']
                    if not event['accepted'] or not names.issuperset(members):
                        continue
                    query = event['query_control']
                    if (query < 0 or query % 8 or not event['carried_at_query']
                            or not event['common_state_target_difference']):
                        raise ValueError(f'Invalid mirrored decision query in {path}: {name}')
                    self.items.append((file, members, query))
        if not self.items:
            raise ValueError('No verified pairs remain in the frozen RGB dataset')

    def __len__(self):
        return len(self.items)

    def sample(self, seed, step):
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, 3187]))
        file, members, query = self.items[int(rng.integers(len(self.items)))]
        horizon = query // 8 + 1
        with h5py.File(self.root / file, 'r') as store:
            base = np.stack([store[name]['images'][:horizon] for name in members])
            marked = np.stack([store[name]['own_images'][:horizon] for name in members])
            actions = np.stack([store[name]['actions'][query:query + 8, :3] for name in members])
        if actions.shape != (2, 8, 3) or base.shape[1] != horizon:
            raise ValueError(f'Incomplete matched action chunk in {file}: {members}')
        return base, marked, actions


def route_pair_loss(model, pairs, seed, step, device, latent_dim):
    base, marked, target = [torch.from_numpy(x).to(device) for x in pairs.sample(seed, step)]
    with torch.no_grad():
        visual, _ = model.base_vision(base)
    context, _ = model.vision(marked)
    rng = torch.Generator(device=device).manual_seed(seed * 1000003 + step)
    z = torch.randn((1, 1, latent_dim), generator=rng, device=device).expand(2, 1, -1)
    actions = model.actor(visual[:, -1:], torch.zeros_like(z), z, context[:, -1:])[:, 0, :8, :3]
    difference = F.smooth_l1_loss(actions[1] - actions[0], target[1] - target[0], beta=.1)
    imitation = F.smooth_l1_loss(actions, target, beta=.1)
    return difference + .25 * imitation
