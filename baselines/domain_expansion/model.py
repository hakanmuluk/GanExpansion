"""One RGB policy with fixed affine subspaces in the pretrained W coordinates."""
from dataclasses import asdict
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from visual_latent16.core import Generator, ModelConfig
from visual_latent16.models import VisualMemory, inference_numerics, load_base


CHECKPOINT_FORMAT = 'ganexpansion_shared_domain_expansion_v1'


def sha256(path):
    with Path(path).open('rb') as reader:
        return hashlib.file_digest(reader, 'sha256').hexdigest()


def factorize(generator):
    """Reproduce the official raw-affine SeFA construction for Cube blocks."""
    weights = torch.cat([layer.style.weight.detach().cpu().double() for layer in generator.blocks])
    _, singular, directions = torch.linalg.svd(weights, full_matrices=False)
    pivots = directions.abs().argmax(dim=1, keepdim=True)
    signs = directions.gather(1, pivots).sign()
    return singular, directions * signs


def sample_styles(generator, count, seed):
    latent = torch.Generator(device='cpu').manual_seed(seed)
    parameter = next(generator.mapping.parameters())
    z = torch.randn(count, generator.config.z_dim, generator=latent)
    with torch.no_grad():
        return torch.cat([mapping(generator, batch.to(parameter)) for batch in z.split(4096)]).cpu()


class Subspaces(nn.Module):
    def __init__(self, mean, directions, singular, cycle_scale):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('directions', directions)
        self.register_buffer('singular_values', singular)
        self.register_buffer('cycle_scale', cycle_scale)

    @classmethod
    def from_pretrained(cls, generator, reserve, samples, seed):
        if not 0 < reserve < generator.config.style_dim or samples < 2 or samples % 2:
            raise ValueError('Reserve fewer than W dimensions and use an even sample count')
        singular, basis = factorize(generator)
        styles = sample_styles(generator, samples, seed).double()
        mean, directions = styles.mean(0), basis.flip(0)[:reserve]
        differences = styles[::2] - styles[1::2]
        differences = differences - (differences @ directions.T) @ directions
        # E|X - Y| = 2/sqrt(pi) for independent unit Gaussians.
        scale = differences.abs().mean() * (torch.pi ** .5 / 2)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('Degenerate projected prior')
        dtype = next(generator.parameters()).dtype
        return cls(mean.to(dtype), directions.to(dtype), singular.to(dtype), scale.to(dtype))

    def forward(self, w, index=None, shift=0.):
        base = w - ((w - self.mean) @ self.directions.T) @ self.directions
        return base if index is None else base + shift * self.directions[index]


def mapping(generator, z):
    if generator.config.route_feature:
        z = torch.cat((z, z[..., :1].sign()), dim=-1)
    return generator.mapping(z)


def synthesis(generator, state, w, *, logits=False):
    config = generator.config
    leading = state.shape[:-1]
    h = F.leaky_relu(generator.state_input(generator.normalize(state).reshape(-1, config.obs_dim)), .2)
    w = w.reshape(-1, config.style_dim)
    for layer in generator.blocks:
        h = layer(h, w)
    output = generator.to_actions(h).reshape(*leading, config.horizon, config.action_dim)
    return output if logits else output.tanh()


class SharedPolicy(nn.Module):
    def __init__(self, vision, generator, subspaces, assignments, shifts, info):
        super().__init__()
        self.vision = vision
        self.generator = generator
        self.subspaces = subspaces
        self.assignments = dict(assignments)
        self.shifts = dict(shifts)
        self.info = dict(info)
        if (set(self.assignments) != set(self.shifts) or 'base' in self.assignments
                or len(set(self.assignments.values())) != len(self.assignments)
                or not all(0 <= i < len(subspaces.directions) for i in self.assignments.values())):
            raise ValueError('Each added skill needs its own saved reserved direction and shift')
        self.generator.mapping.requires_grad_(False)

    def project(self, z, task):
        w = mapping(self.generator, z)
        if task == 'base':
            return self.subspaces(w)
        return self.subspaces(w, self.assignments[task], self.shifts[task])

    def generate(self, visual, z, task, *, project=True, logits=False):
        w = self.project(z, task) if project else mapping(self.generator, z)
        if w.ndim < visual.ndim:
            w = w.unsqueeze(-2).expand(*visual.shape[:-1], w.shape[-1])
        return synthesis(self.generator, visual, w, logits=logits)

    def checkpoint(self, step, provenance):
        return dict(format=CHECKPOINT_FORMAT, step=step, policy=self.state_dict(),
                    model_config=asdict(self.generator.config), info=self.info,
                    assignments=self.assignments, shifts=self.shifts, provenance=provenance)


def initialize(base_path, config, subspaces=None):
    base, checkpoint = load_base(base_path, 'cpu')
    if subspaces is None:
        subspaces = Subspaces.from_pretrained(base.generator, config['reserve'], config['mean_samples'],
                                               config['mean_seed'])
    info = {key: checkpoint['info'][key] for key in ('image_size', 'visual_precision', 'view_count', 'full_fp32')}
    policy = SharedPolicy(base.vision, base.generator, subspaces, config['assignments'], config['shifts'], info)
    return policy, base.encoder, base.discriminator


def load_policy(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['format'] != CHECKPOINT_FORMAT:
        raise ValueError('Expected a shared Domain Expansion checkpoint')
    info = saved['info']
    inference_numerics(info['full_fp32'])
    generator = Generator(ModelConfig(**saved['model_config']))
    vision = VisualMemory(precision=info['visual_precision'], view_count=info['view_count'])
    state = saved['policy']
    buffers = {name: state[f'subspaces.{name}'] for name in
               ('mean', 'directions', 'singular_values', 'cycle_scale')}
    subspaces = Subspaces(buffers['mean'], buffers['directions'], buffers['singular_values'], buffers['cycle_scale'])
    model = SharedPolicy(vision, generator, subspaces, saved['assignments'], saved['shifts'], info)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), saved
