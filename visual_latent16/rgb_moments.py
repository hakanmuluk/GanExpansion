"""Read orientation-sensitive structure from per-camera RGB feature maps."""

import torch
from torch import nn


MOMENT_COUNT = 10


def spatial_moments(weights):
    """Centroid, scale, orientation, and asymmetry for BCHW weight maps."""
    h, w = weights.shape[-2:]
    x = torch.linspace(-1, 1, w, dtype=weights.dtype, device=weights.device)
    y = torch.linspace(-1, 1, h, dtype=weights.dtype, device=weights.device)[:, None]
    mass = weights.sum((-1, -2), keepdim=True)
    distribution = weights / mass.clamp_min(1e-8)
    cx = (distribution * x).sum((-1, -2), keepdim=True)
    cy = (distribution * y).sum((-1, -2), keepdim=True)
    dx, dy = x - cx, y - cy
    radius = (distribution * (dx.square() + dy.square())).sum((-1, -2), keepdim=True).sqrt()
    dx, dy = dx / radius.clamp_min(.04), dy / radius.clamp_min(.04)
    moments = (dx.square() - dy.square(), 2 * dx * dy, dx.pow(3), dx.square() * dy,
               dx * dy.square(), dy.pow(3))
    prefix = torch.cat([mass / (w * h), cx, cy, radius], dim=-1).squeeze(-2)
    return torch.cat([prefix, torch.stack([(distribution * z).sum((-1, -2)) for z in moments], -1)], -1)


class SpatialMomentReadout(nn.Module):
    """Learn separate visual factors and their interactions in the existing context."""

    def __init__(self, inputs, width):
        super().__init__()
        self.norm = nn.LayerNorm(inputs, elementwise_affine=False)
        self.factors = nn.Linear(inputs, 2 * width)
        self.output = nn.Linear(3 * width, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, features):
        first, second = self.factors(self.norm(features)).tanh().chunk(2, dim=-1)
        return self.output(torch.cat((first, second, first * second), -1))
