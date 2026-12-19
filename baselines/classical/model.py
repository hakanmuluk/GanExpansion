"""The exact released full-policy architecture in two initialization modes."""
from dataclasses import asdict

import torch

from visual_latent16.models import BasePolicy, checkpoint_info, fingerprint, load_base
from visual_object_diagnostic16.train_wide_skill_vision import widen


def random_policy():
    # Match the original Base trainer's random narrow initialization followed
    # by its deterministic widening operation. No pretrained weights are read.
    model = BasePolicy('fine', True, action_dim=5, view_count=2, z_dim=16,
                       action_hidden=768)
    model.vision = widen(model.vision)
    model.visual_precision = model.vision.precision
    model.image_size = 256
    return model


def architecture(model):
    return dict(model_config=asdict(model.config), visual_precision=model.visual_precision,
                view_count=model.vision.view_count, image_size=model.image_size,
                full_fp32=model.full_fp32)


def counts(model):
    vision = sum(p.numel() for p in model.vision.parameters())
    generator = sum(p.numel() for p in model.generator.parameters())
    encoder = sum(p.numel() for p in model.encoder.parameters())
    discriminator = sum(p.numel() for p in model.discriminator.parameters())
    return dict(vision=vision, generator=generator, posterior=encoder, discriminator=discriminator,
                deployed_inference=vision+generator, training_only=encoder+discriminator,
                trainable=vision+generator+encoder+discriminator,
                additional_inference_if_base_retained=vision+generator)


def initialize(mode, base, device):
    if mode == 'scratch':
        model = random_policy().to(device)
    elif mode == 'finetune':
        model, saved = load_base(base, device)
        assert saved['info']['live_discriminator_saved']
        # All learned modules, including the saved native training modules,
        # originate in the released checkpoint.
        assert fingerprint(model) == fingerprint_from_state(model, saved['model'])
    else:
        raise ValueError(mode)
    expected = dict(obs_dim=128, action_dim=5, horizon=16, z_dim=16, hidden=768,
                    style_dim=128, blocks=4, encoder_hidden=128, route_feature=False)
    assert architecture(model) == dict(model_config=expected, visual_precision='fine_wide',
                                       view_count=2, image_size=256, full_fp32=True)
    for module in (model.generator, model.encoder, model.discriminator):
        assert torch.count_nonzero(module.obs_mean) == 0
        assert torch.all(module.obs_std == 1)
    return model.train().requires_grad_(True)


def fingerprint_from_state(model, state):
    # load_base already validates every key/shape. Verify the exact tensors
    # directly without constructing another trainable model or mutating it.
    assert model.state_dict().keys() == state.keys()
    assert all(torch.equal(value, state[name]) for name, value in model.state_dict().items())
    return fingerprint(model)


def deployment_state(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
            if name.startswith(('vision.', 'generator.'))}


def metadata(model, extra):
    return checkpoint_info(model, extra)
