"""Standalone Waypoint policy variants using the released frozen RGB Base."""
from dataclasses import replace
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .models import ActionAdapter, SkillPolicy


MODES = ('rank', 'input_conditioning', 'deterministic')
RANKS = (0, 1, 4, 8, 16, 32, 64)


class WaypointAblationActor(ActionAdapter):
    def __init__(self, base, config, *, mode):
        super().__init__(base, config)
        self.mode = mode
        if mode not in ('input_conditioning', 'deterministic'):
            raise ValueError(mode)
        if not config.replace_base_latent or config.rank != 32:
            raise ValueError('Architectural ablations require the released full-latent rank-32 policy')
        if mode == 'input_conditioning':
            self.config = replace(config, output_modulation=False)
            self.modulations = None
            self.output_modulation = None
            # Keep the original common initialization/RNG. A zero projection
            # leaves the native frozen generator unchanged at initialization.
            with torch.random.fork_rng(devices=[]):
                self.input_projection = nn.Linear(config.context_hidden, base.config.hidden)
            nn.init.zeros_(self.input_projection.weight)
            nn.init.zeros_(self.input_projection.bias)
        else:
            # Only the observed visual streams enter context. Eliminate both
            # private latent inputs, including the trainable private mapping.
            self.mapping = None
            old = self.context[0]
            width = base.config.obs_dim + config.context_dim
            with torch.random.fork_rng(devices=[]):
                first = nn.Linear(width, config.context_hidden)
            with torch.no_grad():
                first.weight.copy_(old.weight[:, :width])
                first.bias.copy_(old.bias)
            self.context[0] = first

    def forward(self, state, base_z, new_z=None, context=None, gate=1, return_logits=False):
        if torch.is_tensor(gate):
            if not torch.all((gate == 0) | (gate == 1)):
                raise ValueError('The skill switch must be binary')
            enabled = gate.bool().any()
        else:
            if gate not in (0, 1):
                raise ValueError('The skill switch must be binary')
            enabled = gate == 1
        if not enabled:
            return super().forward(state, base_z, gate=0, return_logits=return_logits)
        if context is None:
            raise ValueError('An enabled Waypoint policy needs the observed skill context')

        c, b = self.config, self.base_config
        x = self.base.normalize(state).reshape(-1, b.obs_dim)
        observed = context.reshape(-1, c.context_dim)
        if self.mode == 'deterministic':
            z = x.new_zeros((len(x), b.z_dim))
            cond = self.context(torch.cat([x, observed], -1))
        else:
            if new_z is None:
                raise ValueError('The stochastic policy needs a full skill latent')
            z = new_z.reshape(-1, c.new_z_dim)
            cond = self.context(torch.cat([x, observed, z, self.mapping(z)], -1))
        w = self.base.mapping(z)
        g = gate.reshape(-1, 1).to(x.dtype) if torch.is_tensor(gate) else gate

        h = self.base.state_input(x) + g * self.input_lora(x)
        if self.mode == 'input_conditioning':
            h = h + g * self.input_projection(cond)
        h = F.leaky_relu(h, .2)
        for index, block in enumerate(self.base.blocks):
            linear = block.linear(h) + g * self.layer_lora[index](h)
            scale, shift = block.style(w).chunk(2, -1)
            if self.modulations is not None:
                ds, dt = self.modulations[index](cond).chunk(2, -1)
                update = F.leaky_relu(block.norm(linear) * (1 + scale + g * ds) + shift + g * dt, .2)
            else:
                update = F.leaky_relu(block.norm(linear) * (1 + scale) + shift, .2)
            h = (h + update) * 2 ** -.5
        out = self.base.to_actions(h) + g * self.output_lora(h)
        if self.output_modulation is not None:
            ds, dt = self.output_modulation(cond).chunk(2, -1)
            out = out * (1 + g * ds) + g * dt

        shape = (*state.shape[:-1], b.horizon, b.action_dim)
        actions, raw = out.tanh().reshape(shape), out.reshape(shape)
        if torch.is_tensor(gate):
            actions = torch.where(gate.bool()[..., None, None], actions, self.base(state, base_z))
            if return_logits:
                raw = torch.where(gate.bool()[..., None, None], raw, self.base_logits(state, base_z))
        return (actions, raw) if return_logits else actions


def build_policy(base, config, mode, encoder_layer_masks=True, *, initialize_discriminator=True):
    if mode not in MODES or config.rank not in RANKS:
        raise ValueError('Unknown Waypoint ablation configuration')
    if mode != 'rank' and config.rank != 32:
        raise ValueError('Architectural ablations use rank 32')
    factory = ActionAdapter if mode == 'rank' else partial(WaypointAblationActor, mode=mode)
    model = SkillPolicy(base, config, encoder_layer_masks, initialize_discriminator,
                        actor_factory=factory)
    if mode == 'deterministic':
        # Construct the common policy first to preserve initialization of the
        # discriminator; the posterior encoder is then absent from the model.
        model.encoder = None
    model.waypoint_ablation_mode = mode
    return model


def parameter_breakdown(model):
    def count(module):
        return sum(p.numel() for p in module.parameters()) if module is not None else 0
    actor = model.actor
    parts = {
        'skill_visual_encoder': count(model.vision),
        'private_mapping': count(actor.mapping),
        'context_network': count(actor.context),
        'lora_input': count(actor.input_lora),
        'lora_hidden': count(actor.layer_lora),
        'lora_output': count(actor.output_lora),
        'hidden_modulation': count(actor.modulations),
        'output_modulation': count(actor.output_modulation),
        'input_conditioning_projection': count(getattr(actor, 'input_projection', None)),
    }
    parts['lora_total'] = sum(parts[k] for k in ('lora_input', 'lora_hidden', 'lora_output'))
    parts['modulation_total'] = parts['hidden_modulation'] + parts['output_modulation']
    inference = sum(parts[k] for k in ('skill_visual_encoder', 'private_mapping', 'context_network',
                                       'lora_total', 'modulation_total', 'input_conditioning_projection'))
    parts.update(additional_inference=inference, posterior_encoder=count(model.encoder),
                 discriminator=count(model.discriminator),
                 frozen_base_inference=count(model.base_vision) + count(actor.base),
                 frozen_base_training_only=count(actor.original_encoder))
    parts['trainable_generator_encoder'] = inference + parts['posterior_encoder']
    parts['all_trainable'] = parts['trainable_generator_encoder'] + parts['discriminator']
    parts['total_deployed_inference'] = parts['frozen_base_inference'] + inference
    return parts
