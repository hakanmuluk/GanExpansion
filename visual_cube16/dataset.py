"""RGB/action-only views of demonstrations; legacy style fields are never read."""
from pathlib import Path
import hashlib
import json
import h5py
import numpy as np
import torch
from visual_cube.dataset import check_images, chunks


class Episodes(torch.utils.data.Dataset):
    def __init__(self, root, task, transport_labels=None, *, recovery_history=False,
                 avoidance_preferences=None, clearance_labels=None, push_contact_labels=None,
                 keepout_geometry=None, grasp_motion_labels=None, push_pose_labels=None,
                 rgb_stream="paired"):
        self.task = task
        if rgb_stream not in ("paired", "marked") or (rgb_stream == "marked" and task == "base"):
            raise ValueError("Marked-only RGB requires a target skill")
        self.rgb_stream = rgb_stream
        self.items = []
        self.recovery_history = recovery_history
        self.avoidance_preferences = avoidance_preferences
        self.clearance_labels = clearance_labels
        self.push_contact_labels = push_contact_labels
        self.keepout_geometry = keepout_geometry
        self.grasp_motion_labels = grasp_motion_labels
        self.push_pose_labels = push_pose_labels
        self.transport_labels = Path(transport_labels) if transport_labels else None
        self.label_manifest = {}
        if self.transport_labels:
            metadata = json.loads((self.transport_labels / 'DONE.json').read_text())
            assert metadata['complete'] and metadata['loss_labels_only']
            self.label_manifest = {row['file']: row for row in metadata['files_manifest']}
        for path in sorted((Path(root) / task / 'train').glob('*.h5')):
            if '.writing.' in path.name:
                continue
            if self.transport_labels:
                row = self.label_manifest[path.name]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == row['source_sha256']
                assert hashlib.sha256((self.transport_labels / path.name).read_bytes()).hexdigest() == row['labels_sha256']
            with h5py.File(path) as file:
                for name, episode in file.items():
                    required = {'images', 'actions'} | ({'own_images'} if task != 'base' else set())
                    # Legacy labels may remain in immutable source files. They
                    # are excluded from every returned batch and never indexed.
                    assert required <= set(episode)
                    assert set(episode) <= required | {'base_z', 'private_z'}
                    if self.recovery_history:
                        start, end = (int(episode.attrs[key]) for key in ('supervise_from', 'supervise_until'))
                        includes_reset = (episode.attrs.get('verified_policy_replay', False) or
                                          episode.attrs.get('verified_teacher_from_reset', False))
                        first_control = 0 if includes_reset else 8
                        if (start < first_control or start % 8 or not start < end <= len(episode['actions']) or
                                episode['private_z'].shape != (16,)):
                            raise ValueError(f'Invalid recovery history in {path}')
                    for field in required & {'images', 'own_images'}:
                        check_images(self, episode[field])
                    if bool(episode.attrs['success']):
                        self.items.append((path, name))
        if not self.items:
            raise ValueError('No successful RGB/action demonstrations')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, name = self.items[index]
        with h5py.File(path) as file:
            episode = file[name]
            actions = episode['actions'][:]
            n = len(actions)
            steps = (n + 7) // 8
            images = episode['images']
            if self.rgb_stream == 'marked':
                data = {'images': episode['own_images'][:]}
            else:
                pixels = images[:]
                data = {'images': pixels}
                if self.task != 'base':
                    own_images = episode['own_images']
                    data['own_images'] = pixels if own_images.id == images.id else own_images[:]
            if self.recovery_history:
                start, end = (int(episode.attrs[key]) for key in ('supervise_from', 'supervise_until'))
                code = episode['private_z'][:]
                lift = int(episode.attrs.get('lift_control', 0))
                if not np.isfinite(code).all():
                    raise ValueError(f'Invalid recorded recovery code in {path}')
                if lift and not start < lift <= end:
                    raise ValueError(f'Invalid recovered lift time in {path}')
        assert 0 < n <= 240 and actions.shape == (n, 5)
        result = {}
        for field, array in data.items():
            assert len(array) == steps
            padded = np.zeros((30, *array.shape[1:]), np.uint8)
            padded[:steps] = array
            result[field] = torch.from_numpy(padded)
        padded = np.zeros((240, 5), np.float32)
        padded[:n] = actions
        result.update(actions=torch.from_numpy(padded), lengths=torch.tensor(n), observations=torch.tensor(steps))
        if self.recovery_history:
            result.update(supervise_from=torch.tensor(start), supervise_until=torch.tensor(end),
                          rollout_latent=torch.from_numpy(code.astype(np.float32, copy=False)),
                          recovered_lift=torch.tensor(lift))
        if self.avoidance_preferences is not None:
            label = self.avoidance_preferences.get(path.stem)
            unsafe = torch.zeros(8, 3)
            unsafe_mask = torch.zeros(8)
            if label is not None:
                target = torch.as_tensor(label['actions'], dtype=torch.float32)
                if (label['query'] != start or not 1 <= len(target) <= 8 or target.shape[1:] != (3,)
                        or not target.isfinite().all() or start + len(target) > end):
                    raise ValueError(f'Invalid avoidance preference for {path}')
                unsafe[:len(target)] = target
                unsafe_mask[:len(target)] = 1
            result.update(unsafe_translation=unsafe, unsafe_mask=unsafe_mask)
        if self.clearance_labels is not None:
            clearance = torch.zeros(30, 8)
            derivative = torch.zeros(30, 8, 3)
            measured = torch.zeros(30, 8)
            for label in self.clearance_labels.get(path.stem, ()):
                control = label['control']
                gap = torch.as_tensor(label['clearance'], dtype=torch.float32)
                slope = torch.as_tensor(label['derivative'], dtype=torch.float32)
                if (control % 8 or not start <= control <= end - 8 or measured[control // 8].any()
                        or gap.shape != (8,) or slope.shape != (8, 3)
                        or not gap.isfinite().all() or not slope.isfinite().all()):
                    raise ValueError(f'Invalid Keepout clearance label for {path}')
                clearance[control // 8] = gap
                derivative[control // 8] = slope
                measured[control // 8] = 1
            result.update(clearance=clearance, clearance_derivative=derivative, clearance_mask=measured)
        if self.push_contact_labels is not None:
            outcome = torch.zeros(30, 2)
            derivative = torch.zeros(30, 2, 3)
            measured = torch.zeros(30, 2, dtype=torch.bool)
            for label in self.push_contact_labels.get(path.stem, ()):
                control = label['control']
                current = torch.as_tensor(label['reference'], dtype=torch.float32)
                slope = torch.as_tensor(label['derivative'], dtype=torch.float32)
                valid = torch.as_tensor(label['valid'], dtype=torch.bool)
                if (control % 8 or not start <= control <= end - 8 or measured[control // 8].any()
                        or current.shape != (2,) or slope.shape != (2, 3) or valid.shape != (2,)
                        or not current.isfinite().all() or not slope.isfinite().all() or not valid.any()):
                    raise ValueError(f'Invalid PushBox outcome label for {path}')
                outcome[control // 8] = current
                derivative[control // 8] = slope
                measured[control // 8] = valid
            result.update(push_contact_outcome=outcome, push_contact_derivative=derivative,
                          push_contact_mask=measured)
        if self.push_pose_labels is not None:
            poses = torch.zeros(30, 7)
            measured = torch.zeros(30, dtype=torch.bool)
            for label in self.push_pose_labels.get(path.stem, ()):
                control = label['control']
                pose = torch.as_tensor(label['pose'], dtype=torch.float32)
                if (control % 8 or not start <= control < end or measured[control // 8] or
                        pose.shape != (7,) or not pose.isfinite().all()):
                    raise ValueError(f'Invalid contact pose for {path}')
                poses[control // 8] = pose
                measured[control // 8] = True
            result.update(push_contact_pose=poses, push_pose_mask=measured)
        if self.keepout_geometry is not None:
            geometry = torch.zeros(30, 4)
            geometry_weights = torch.zeros(30)
            label = self.keepout_geometry.get(path.stem)
            if label is not None:
                positions = torch.as_tensor(label['targets'], dtype=torch.float32)
                importance = torch.as_tensor(label['weights'], dtype=torch.float32)
                if (positions.shape != (steps, 4) or importance.shape != (steps,)
                        or not positions.isfinite().all() or not ((importance >= 1) & (importance <= 3)).all()):
                    raise ValueError(f'Invalid Keepout geometry labels for {path}')
                geometry[:steps] = positions
                geometry_weights[:steps] = importance
            result.update(keepout_geometry=geometry, keepout_geometry_weights=geometry_weights)
        if self.grasp_motion_labels is not None:
            jacobian = torch.zeros(30, 5, 4)
            measured = torch.zeros(30, dtype=torch.bool)
            for entry in self.grasp_motion_labels.get(path.stem, ()):
                control = entry['control']
                value = torch.as_tensor(entry['jacobian'], dtype=torch.float32)
                if (control % 8 or not start <= control <= end - 8 or measured[control // 8]
                        or value.shape != (5, 4) or not value.isfinite().all()):
                    raise ValueError(f'Invalid grasp motion label for {path}')
                jacobian[control // 8] = value
                measured[control // 8] = True
            result.update(grasp_motion_jacobian=jacobian, grasp_motion_mask=measured)
        weights = np.ones(steps, np.float32)
        if self.transport_labels:
            with h5py.File(self.transport_labels / path.name) as file:
                assert file.attrs['no_policy_input']
                weights = file[name][:]
                assert weights.shape == (steps,) and np.isin(weights, [1., 3.]).all()
        padded_weights = np.zeros(30, np.float32)
        padded_weights[:steps] = weights
        result['loss_weights'] = torch.from_numpy(padded_weights)
        return result


class FeedbackEpisodes(torch.utils.data.Dataset):
    """Causal RGB prefixes and target chunks; no teacher latent labels."""
    def __init__(self, root):
        self.items = sorted(Path(root).glob('*.h5'))
        if not self.items:
            raise ValueError('No RGB feedback episodes')
        for path in self.items:
            with h5py.File(path) as file:
                assert {'images', 'targets'} <= set(file) <= {'images', 'targets', 'base_z'}
                check_images(self, file['images'])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        with h5py.File(self.items[index]) as file:
            images, targets = file['images'][:], file['targets'][:]
        n = len(images)
        assert 0 < n <= 30 and targets.shape == (n, 16, 5)
        padded = np.zeros((30, *images.shape[1:]), np.uint8)
        padded[:n] = images
        actions = np.zeros((30, 16, 5), np.float32)
        actions[:n] = targets
        mask = np.zeros((30, 16), np.float32)
        mask[:n] = 1.
        return dict(images=torch.from_numpy(padded), targets=torch.from_numpy(actions),
                    mask=torch.from_numpy(mask), observations=torch.tensor(n))


class SkillGridEpisodes(torch.utils.data.Dataset):
    """Unlabelled same-state target chunks, with their observed RGB prefix."""
    def __init__(self, root, task, *, approach_only=False, rollout_latents=None):
        self.items = []
        self.approach_only = approach_only
        self.rollout_latents = rollout_latents
        root = Path(root)
        done = json.loads((root / 'DONE.json').read_text())
        assert done['complete'] and done['no_numeric_state_fields']
        for path in sorted(root.glob('*.h5')):
            if '.writing.' in path.name:
                continue
            with h5py.File(path) as file:
                assert file.attrs['skill'] == task
                assert file.attrs['native_integration_render_and_model_fields_checked_bitwise']
                assert file.attrs['own_region_only'] and not file.attrs['other_skill_observed']
                for field in ['images', 'own_images']:
                    check_images(self, file[field])
                assert file['targets'].shape == (len(file['query_steps']), 18, 16, 5)
                for query, step in enumerate(file['query_steps'][:]):
                    assert 0 <= step < len(file['images']) <= 30
                    if self.approach_only and step >= 5:
                        continue
                    mask = file['mask'][query]
                    if (mask[..., :8] if self.approach_only else mask).any():
                        if self.rollout_latents is not None and path.name not in self.rollout_latents:
                            raise ValueError(f'Missing logged rollout latent for {path.name}')
                        self.items.append((path, query, int(step) + 1))
        if not self.items:
            raise ValueError('No valid own-image feedback queries')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, query, n = self.items[index]
        with h5py.File(path) as file:
            result = {field: torch.from_numpy(file[field][query]) for field in ['targets', 'mask']}
            if self.approach_only:
                result['mask'][..., 8:] = 0
            for field in ['images', 'own_images']:
                data = file[field][:n]
                padded = np.zeros((30, *data.shape[1:]), np.uint8)
                padded[:n] = data
                result[field] = torch.from_numpy(padded)
        result['observations'] = torch.tensor(n)
        if self.rollout_latents is not None:
            latent = torch.tensor(self.rollout_latents[path.name], dtype=torch.float32)
            if latent.shape != (16,) or not torch.isfinite(latent).all():
                raise ValueError(f'Expected a finite logged 16D rollout latent for {path.name}')
            result['rollout_latent'] = latent
        return result
