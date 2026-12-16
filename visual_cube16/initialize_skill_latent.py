"""Transfer an adapter's trained RGB and action weights to a fresh 16D skill."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from visual_latent16.models import DIM, SkillPolicy, inference_checkpoint, load_base, load_skill

from .extend_adapters import sha256


def transfer_adapter(model, source):
    """Preserve the old policy at zero private code for every generator code."""
    base_dim = model.actor.base_config.z_dim
    original = source.actor.config
    if original.new_z_dim != 1 or original.replace_base_latent or original.sign_feature:
        raise ValueError("Expected a learned scalar adapter on the same frozen base")
    if replace(original, new_z_dim=base_dim, replace_base_latent=True) != model.actor.config:
        raise ValueError("Source and destination adapter configurations differ")
    if source.frozen_reference != model.frozen_reference or source.vision.precision != model.vision.precision:
        raise ValueError("Source and destination use different RGB or frozen base weights")
    previous = source.state_dict()
    state = model.state_dict()
    if set(state) != set(previous):
        raise ValueError("Source and destination differ beyond their latent interfaces")

    encoder_rows = "encoder.temporal.0.weight"
    encoder_head = "encoder.head.0.weight"
    mapping = "actor.mapping.0.weight"
    for name, target in state.items():
        if name == mapping:
            state[name] = torch.zeros_like(target)
        elif name == encoder_rows:
            weight = previous[name]
            state[name] = torch.cat((weight[:, :2 * DIM], weight[:, 2 * DIM + base_dim:]), dim=1)
        elif name == encoder_head:
            state[name] = previous[name][:, :-base_dim]
        elif not name.startswith(("encoder.mu.", "encoder.logvar.")):
            state[name] = previous[name]
    model.load_state_dict(state, strict=True)
    model.assert_frozen()


def verify_actions(model, source):
    generator = torch.Generator(device="cpu").manual_seed(48204)
    device = next(model.parameters()).device
    base_dim = model.actor.base_config.z_dim
    vision = torch.randn((8, DIM), generator=generator).to(device)
    context = torch.randn((8, DIM), generator=generator).to(device)
    code = torch.randn((8, base_dim), generator=generator).to(device)
    zero = torch.zeros_like(code)
    with torch.no_grad():
        before = source.actor(vision, code, zero[:, :1], context)
        after = model.actor(vision, zero, code, context)
    if not torch.equal(before, after):
        raise RuntimeError("Transferring the adapter changed its initial active actions")


def initialize_from_adapter(model, base, path, task, device):
    source, checkpoint = load_skill(path, base, device)
    if checkpoint["task"] != task or checkpoint["info"]["teacher_code_fields_read"]:
        raise ValueError("Expected a compatible adapter trained for this task")
    transfer_adapter(model, source)
    verify_actions(model, source)
    return {"source_checkpoint_sha256": sha256(Path(path)), "source_step": checkpoint["step"],
            "initial_actions_bitwise_equal_at_neutral_scalar": True,
            "new_posterior_heads": True, "new_optimizer": True, "assigned_latent_dimensions": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--task", choices=("keepout", "waypoint", "pushbox", "tshape"), required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if sha256(args.source) != args.source_sha256:
        raise ValueError("The source adapter no longer matches the validated checkpoint")
    base, _ = load_base(args.base)
    old, checkpoint = load_skill(args.source, base)
    config = replace(old.actor.config, new_z_dim=base.config.z_dim, replace_base_latent=True)
    model = SkillPolicy(base, config, old.encoder.masked_layers)
    if checkpoint["task"] != args.task or checkpoint["info"]["teacher_code_fields_read"]:
        raise ValueError("Expected a compatible adapter trained for this task")
    transfer_adapter(model, old)
    verify_actions(model, old)
    metadata = {"image_size": checkpoint["info"]["image_size"], "teacher_code_fields_read": False,
                "latent_transfer_source_sha256": args.source_sha256, "latent_transfer_source_step": checkpoint["step"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.pt")
    torch.save(inference_checkpoint(model, args.task, 0, metadata), temporary)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
