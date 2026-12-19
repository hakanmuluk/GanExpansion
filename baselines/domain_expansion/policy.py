"""Factory for the unchanged Cube RGB benchmark."""
from functools import lru_cache
from pathlib import Path

import torch

from .model import load_policy


def rgb_for_task(task, unmarked, marked):
    if task == 'base':
        return unmarked
    if marked is None:
        raise ValueError('A spatial skill requires its recorded marked RGB views')
    return marked


@lru_cache(maxsize=1)
def _model(checkpoint, device):
    return load_policy(checkpoint, device)[0]


class RolloutPolicy:
    def __init__(self, model, task, base_z, device):
        self.model = model
        self.task = task
        if task != 'base' and task not in model.assignments:
            raise ValueError(f'No expanded domain in the checkpoint for {task}')
        self.device = device
        self.code = torch.as_tensor(base_z, device=device, dtype=torch.float32).reshape(1, model.generator.config.z_dim)
        self.hidden = None

    @torch.inference_mode()
    def predict(self, base_rgb, own_rgb):
        chosen = rgb_for_task(self.task, base_rgb, own_rgb)
        visual = torch.as_tensor(chosen, device=self.device)
        size = self.model.info['image_size']
        if visual.dtype != torch.uint8 or visual.shape != (self.model.vision.view_count, 3, size, size):
            raise ValueError('Expected two native uint8 RGB views of the trained image size')
        features, self.hidden = self.model.vision(visual[None, None], self.hidden)
        actions = self.model.generate(features[:, 0], self.code, self.task)[0].clone()
        actions[:, 4] = torch.where(actions[:, 4] >= 0, 1.0, -1.0)
        return actions.cpu().numpy()


def build(*, task, base, checkpoint, device, base_z, skill_z):
    """Use the Base draw and the expanded checkpoint alone at deployment."""
    if not checkpoint:
        raise ValueError('The baseline factory requires --checkpoint')
    path = Path(checkpoint).resolve()
    model = _model(str(path), device)
    return RolloutPolicy(model, task, base_z, device)
