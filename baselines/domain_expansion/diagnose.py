"""Measure the pretrained W decomposition and normalized action sensitivity."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from visual_cube16.dataset import Episodes

from .model import factorize, initialize, mapping, sha256, synthesis
from .train import atomic_save, read, setup_devices, write_json
from .verify import CONFIG, require


def quantiles(value):
    value = value.flatten().float().cpu()
    points = torch.tensor([0., .05, .5, .95, 1.])
    return dict(mean=value.mean().item(), std=value.std(unbiased=False).item(),
                percentiles=dict(zip(('min', 'p05', 'median', 'p95', 'max'), torch.quantile(value, points).tolist())))


def action_effect(policy, visual, reference, w):
    output = synthesis(policy.generator, visual, w)
    delta = output - reference
    return dict(action_rmse=quantiles(delta.square().mean(dim=(-2, -1)).sqrt()),
                component_rmse=delta.square().mean(dim=(0, 1)).sqrt().tolist(),
                tanh_saturation=float((output.abs() >= .98).float().mean()),
                xyz_yaw_saturation=float((output[..., :4].abs() >= .98).float().mean()),
                gripper_decision_change=float(((output[..., 4] >= 0) != (reference[..., 4] >= 0)).float().mean()),
                finite=bool(output.isfinite().all()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True, help='Verified source training root')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--styles', type=int, default=8192)
    args = parser.parse_args()
    cfg = read(args.config)
    require(sha256(args.base) == cfg['base_sha256'], 'Unexpected pretrained checkpoint')
    setup_devices(cfg['mean_seed'])
    policy, _, _ = initialize(args.base, cfg)
    singular, directions = factorize(policy.generator)
    policy = policy.to(args.device).eval().requires_grad_(False)
    dataset = Episodes(args.data, 'base')
    cpu_rng = torch.Generator().manual_seed(cfg['mean_seed'] + 1)
    indices = torch.randperm(len(dataset), generator=cpu_rng)[:args.episodes].tolist()
    latent = torch.randn(args.styles, policy.generator.config.z_dim, generator=cpu_rng).to(args.device)
    with torch.no_grad():
        context = []
        for index in indices:
            row = dataset[index]
            images = row['images'][None, :int(row['observations'])].to(args.device)
            visual, _ = policy.vision(images)
            context.append(visual[0])
        visual = torch.cat(context)
        styles = mapping(policy.generator, latent)
        basis = directions.to(styles)
        coordinates = (styles - policy.subspaces.mean) @ basis.T
        sigma = coordinates.std(0)
        selected_indices = list(range(len(singular) - 1, len(singular) - 1 - cfg['reserve'], -1))
        base_w = policy.subspaces(styles[:len(visual)])
        v = policy.subspaces.directions[cfg['assignments'][cfg['task']]]
        reference = policy.generator(visual, latent[:len(visual)])
        torch.testing.assert_close(reference, policy.generate(visual, latent[:len(visual)], 'base', project=False),
                                   rtol=0, atol=0)
        base_actions = synthesis(policy.generator, visual, base_w)
        count = cfg['assignments'][cfg['task']]
        direct = policy.project(latent[:len(visual)], cfg['task'])
        random_v = torch.randn(v.shape, generator=cpu_rng).to(v)
        random_v = random_v / random_v.norm()
        sensitivity = {}
        for label, direction in (('dormant', v), ('random', random_v), ('largest_singular', basis[0])):
            observed_sd = ((styles - policy.subspaces.mean) @ direction).std().item()
            sensitivity[label] = {str(shift): action_effect(policy, visual, base_actions, base_w + shift * direction)
                                  for shift in (3 * observed_sd, 20.)}
        style_outputs = []
        for block in policy.generator.blocks:
            raw = block.style(styles)
            scale, offset = raw.chunk(2, -1)
            style_outputs.append(dict(scale=quantiles(scale), shift=quantiles(offset),
                                      dormant_unit_effect_rms=block.style.weight.mv(v).square().mean().sqrt().item()))
        unit_affine = torch.cat([block.style.weight.mv(v) for block in policy.generator.blocks]).square().mean().sqrt()
        prior_affine = torch.cat([F.linear(styles - styles.mean(0), block.style.weight)
                                  for block in policy.generator.blocks], -1).square().mean().sqrt()
        suggested = float(prior_affine / unit_affine)
        report = dict(
            base_sha256=cfg['base_sha256'], training_context_episodes=len(indices), visual_steps=len(visual),
            style_samples=args.styles, singular_values=singular.tolist(), selected_direction_indices=selected_indices,
            selected_singular_values=[singular[i].item() for i in selected_indices],
            style_norm=quantiles(styles.norm(dim=-1)), centered_style_norm=quantiles((styles-policy.subspaces.mean).norm(dim=-1)),
            per_direction_std=sigma.tolist(), style_affines=style_outputs,
            projected_base=action_effect(policy, visual, reference, base_w),
            displaced_reference=action_effect(policy, visual, base_actions, base_w + 20. * v),
            configured_shift=cfg['shifts'][cfg['task']], configured_effect=action_effect(policy, visual, base_actions, direct),
            selected_direction_std=sigma[selected_indices[count]].item(), sensitivity=sensitivity,
            affine_rms_calibration_candidate=suggested,
            affine_rms_calibration_formula='global RMS of A(w - E[w]) divided by global RMS of A v',
            original_action_tanh_saturation=float((reference.abs() >= .98).float().mean()),
            projected_cycle_scale=policy.subspaces.cycle_scale.item(), bypass_bitwise_equal=True)

    code = latent[:8].detach().requires_grad_(True)
    jac = torch.vmap(torch.func.jacrev(lambda z: policy.project(z, 'base')))(code)
    spectrum = torch.linalg.svdvals(jac.detach())
    report['local_projected_mapping_ranks'] = ((spectrum > spectrum[:, :1] * 1.e-5).sum(1)).tolist()
    report['local_projected_mapping_smallest_singular'] = spectrum[:, -1].tolist()
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'diagnostics.json', report)
    atomic_save(args.out / 'pretrained_projected.pt', policy.checkpoint(0, dict(base_sha256=cfg['base_sha256'], config=cfg)))
    print({key: report[key] for key in ('style_norm', 'selected_singular_values', 'projected_base',
                                      'displaced_reference', 'affine_rms_calibration_candidate')})


if __name__ == '__main__':
    main()
