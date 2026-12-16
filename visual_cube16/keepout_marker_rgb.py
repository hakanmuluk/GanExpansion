"""Increase visibility of an existing keepout outline using aligned RGB views."""

import torch
from torch.nn import functional


def emphasize(shared, marked):
    base = torch.from_numpy(shared)
    rgb = torch.from_numpy(marked)
    difference = (rgb.to(torch.int16) - base).abs().amax(dim=-3)
    visible = difference > 2
    height, width = visible.shape[-2:]
    expanded = functional.max_pool2d(visible.reshape(-1, 1, height, width).float(), 5, stride=1, padding=2)
    border = expanded.reshape_as(visible).bool() & ~visible
    red = torch.tensor((255, 15, 20), dtype=torch.int16).reshape(1, 1, 3, 1, 1)
    result = torch.where(border.unsqueeze(-3), (rgb.to(torch.int16) + red + 1) // 2, rgb)
    return result.to(torch.uint8).numpy(), int(visible.sum()), int(border.sum())
