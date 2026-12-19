"""Train the shared Base-to-Waypoint policy from the verified released inputs."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.utils.data import Subset

from visual_cube.recipes import recipe_for
from visual_cube16.batchstream import BatchStream
from visual_cube16.dataset import Episodes
from visual_latent16.models import fingerprint

from .model import initialize, sha256
from .objectives import align_unmarked_batch, policy_losses
from .verify import CONFIG, require


def read(path):
    return json.loads(path.read_text())


def write_json(path, value):
    staged = path.with_suffix('.writing')
    staged.write_text(json.dumps(value, indent=2) + '\n')
    staged.replace(path)


def atomic_save(path, value):
    staged = path.with_suffix('.writing')
    torch.save(value, staged)
    staged.replace(path)


def verify_receipt(args, cfg):
    receipt = read(args.receipt)
    require(receipt['training_only'] and receipt['base_sha256'] == cfg['base_sha256'] == sha256(args.base),
            'Use the exact pretrained Base checkpoint and a training-only receipt')
    target = receipt['target']
    require(target['historical_manifest_sha256'] == cfg['target_manifest_sha256'] and
            target['demonstrations'] == cfg['target_demonstrations'] and
            target['shard_count'] == cfg['target_shards'],
            'The training receipt must authenticate the original target membership')
    if cfg.get('domain') == 'tworoom':
        require(target.get('reconstruction_recipe_sha256') == cfg['target_reconstruction_recipe_sha256'] and
                target.get('original_training_index_membership_verified') is True and
                target.get('historical_per_shard_counts_verified') is True,
                'Use the verified released TwoRoom reconstruction recipe and training membership')
    elif 'target_replay_recipe_sha256' in cfg:
        require(target.get('target_recipe_sha256') == cfg['target_replay_recipe_sha256']
                and target.get('exact_original_action_labels') is True
                and target.get('exact_original_episode_membership') is True,
                'The training receipt must authenticate every original target action and episode')
    else:
        require(target['exact_original_hdf5'], 'The training receipt must authenticate the original target RGB shards')
    if args.source_data_free:
        require(receipt.get('source_data_free') is True and 'source' not in receipt
                and receipt.get('alignment_observations') == 'target.images',
                'Use a source-data-free receipt with no source dataset')
    else:
        require(not receipt.get('source_data_free') and 'source' in receipt
                and receipt['source']['replay_recipe_sha256'] == cfg['source_recipe_sha256'],
                'The training receipt must authenticate the original source dataset')
        if cfg.get('domain') == 'tworoom':
            source = receipt['source']
            require(source['historical_manifest_sha256'] == cfg['source_manifest_sha256'] and
                    source['demonstrations'] == cfg['source_demonstrations'] and
                    source['shard_count'] == cfg['source_shards'] and
                    source['original_training_index_membership_verified'] and
                    source['historical_per_shard_counts_verified'],
                    'Use the verified released TwoRoom Base reconstruction')
        if 'source_training_receipt_sha256' in cfg:
            require(receipt['source'].get('prior_training_receipt_sha256') ==
                    cfg['source_training_receipt_sha256'],
                    'The full variant must reuse the exact rendered source shards from the Waypoint run')
    require((receipt['target_updates'], receipt['target_batch'], receipt['target_seed']) ==
            (cfg['steps'], cfg['batch'], cfg['seed']), 'The released target exposure budget must match')
    roles = [('target', cfg['task'])]
    if not args.source_data_free:
        roles.append(('source', 'base'))
    for role, task in roles:
        rows = receipt[role]
        root = Path(rows['root'])
        files = sorted((root / task / 'train').glob('*.h5'))
        expected = {root / row['path']: row for row in rows['shards']}
        require(set(files) == set(expected), f'{role} corpus membership has changed')
        for file in files:
            row = expected[file]
            require(file.stat().st_size == row['bytes'] and sha256(file) == row['sha256'],
                    f'{role} corpus no longer matches verified shard {file}')
    return receipt


def dataset(rows, task, maximum):
    data = Episodes(rows['root'], task)
    membership = [[path.name, group] for path, group in data.items]
    require(membership == rows['ordered_training_episodes'], 'The original sorted episode order has changed')
    return Subset(data, range(min(maximum, len(data)))) if maximum else data


def batch_on(stream, device):
    return {name: value.to(device) for name, value in next(stream).items()}


def grad_norm(parameters, previous=None):
    pieces = []
    for index, parameter in enumerate(parameters):
        grad = parameter.grad
        before = None if previous is None else previous[index]
        if grad is not None:
            residual = grad.detach() if before is None else grad.detach() - before
            pieces.append(residual.square().sum())
        elif before is not None:
            pieces.append(before.square().sum())
    return torch.stack(pieces).sum().sqrt().item() if pieces else 0.


def metrics(terms, recipe, scale, multiplier=1., align=0.):
    weights = dict(reconstruction=recipe.rec, latent_cycle=recipe.latent, kl=recipe.kl,
                   adversarial=scale, discriminator=1., alignment=align)
    return dict(raw={k: v.detach().item() for k, v in terms.items()},
                weighted={k: v.detach().item() * weights[k] * (multiplier if k != 'alignment' else 1.)
                          for k, v in terms.items() if k != 'discriminator'})


def setup_devices(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke-steps', type=int)
    parser.add_argument('--smoke-episodes', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--source-data-free', action='store_true')
    args = parser.parse_args()
    cfg = read(args.config)
    if args.source_data_free:
        require(cfg['alignment_weight'] > 0, 'The source-data-free variant requires positive alignment weight')
        cfg = dict(cfg, source_weight=0., source_data_free=True)
    task = cfg['task']
    device = torch.device(args.device)
    smoke = args.smoke_steps is not None
    if (smoke and not 0 < args.smoke_steps < cfg['steps']
            or args.smoke_episodes is not None and (not smoke or args.smoke_episodes < 1)):
        parser.error('Use a shorter smoke run to limit episodes')
    steps = args.smoke_steps or cfg['steps']
    receipt = verify_receipt(args, cfg)
    output = args.out
    output.mkdir(parents=True, exist_ok=args.resume is not None)
    if (output / 'DONE.json').exists():
        parser.error('The run already completed. Use a new run directory.')
    setup_devices(cfg['seed'])
    train_target = dataset(receipt['target'], task, args.smoke_episodes)
    streams = dict(target=BatchStream(train_target, cfg['batch'], cfg['seed'] + 202))
    if not args.source_data_free:
        train_source = dataset(receipt['source'], 'base', args.smoke_episodes)
        streams['source'] = BatchStream(train_source, cfg['batch'], cfg['source_seed'] + 202)
    policy, encoder, source_d = initialize(args.base, cfg)
    policy.vision.activation_checkpointing = cfg.get('activation_checkpointing', True)
    teacher = deepcopy(policy).to(device).eval().requires_grad_(False) if cfg['alignment_weight'] else None
    initial_teacher = fingerprint(teacher) if teacher is not None else None
    target_d = (source_d if args.source_data_free else deepcopy(source_d)).to(device)
    discriminators = {'target': target_d}
    if not args.source_data_free:
        discriminators['source'] = source_d.to(device)
    policy = policy.to(device)
    encoder = encoder.to(device)
    trainable = [p for module in (policy, encoder) for p in module.parameters() if p.requires_grad]
    ge = torch.optim.Adam(trainable, lr=cfg['lr'], betas=(.5, .99))
    ds = {role: torch.optim.Adam(model.parameters(), lr=cfg['lr'] * .5, betas=(.5, .99))
          for role, model in discriminators.items()}
    target_recipe = recipe_for(cfg.get('target_objective_recipe', task), 'published')
    source_recipe = None if args.source_data_free else recipe_for('base', 'published')
    source_cache = None
    if (not args.source_data_free and teacher is not None and
            ('source_training_receipt_sha256' in cfg or cfg.get('domain') == 'tworoom')):
        from visual_cube16.train_posterior_sample import FrozenVisualCache
        source_cache = FrozenVisualCache(teacher.vision, train_source, device)
    provenance = dict(base_sha256=receipt['base_sha256'], receipt_sha256=sha256(args.receipt),
                      target_manifest_sha256=receipt['target']['historical_manifest_sha256'],
                      protocol_sha256=receipt['protocol_sha256'], config=cfg, smoke_steps=args.smoke_steps,
                      smoke_episodes=args.smoke_episodes)
    if source_cache is not None:
        provenance['source_visual_cache'] = 'frozen teacher causal features of verified Base replay'
    reuse_target_visual = args.source_data_free and (
        receipt['target'].get('unmarked_and_marked_hdf5_links') == receipt['target']['demonstrations'])
    if reuse_target_visual:
        provenance['shared_target_views'] = 'reuse identical current-batch trainable RGB features'
    start = 0
    elapsed = 0.
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        require(saved['provenance'] == provenance, 'Resume requires the same verified data and experiment configuration')
        policy.load_state_dict(saved['policy'])
        encoder.load_state_dict(saved['encoder'])
        ge.load_state_dict(saved['optimizer'])
        for role, model in discriminators.items():
            model.load_state_dict(saved[role + '_d'])
            ds[role].load_state_dict(saved['optimizer_d'][role])
            streams[role].load_state_dict(saved['streams'][role])
        torch.set_rng_state(saved['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        start, elapsed = saved['step'], saved['seconds']
    else:
        atomic_save(output / 'pretrained_projected.pt', policy.checkpoint(0, provenance))
        write_json(output / 'config.json', provenance)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    policy.train()
    encoder.train()
    update_source = not args.source_data_free and bool(cfg['source_weight'] or cfg['alignment_weight'])
    with (output / 'train.jsonl').open('a', buffering=1) as journal:
        for step in range(start + 1, steps + 1):
            log = step == 1 or step % cfg['log_every'] == 0 or step == steps
            ge.zero_grad(set_to_none=True)
            target = batch_on(streams['target'], device)
            if reuse_target_visual:
                require(torch.equal(target['images'], target['own_images']),
                        'Shared-view optimization requires the identical paired RGB tensors')
            target_loss, target_terms, target_scale = policy_losses(
                policy, encoder, target_d, ds['target'], target, task, step, target_recipe,
                cfg['adversarial_warmup'], shared_target_teacher=teacher if reuse_target_visual else None)
            if not target_loss.isfinite():
                raise FloatingPointError(f'Nonfinite target loss at {step}')
            alignment_total = 0.
            if reuse_target_visual and not log:
                alignment_weighted = cfg['alignment_weight'] * target_terms['alignment']
                if not alignment_weighted.isfinite():
                    raise FloatingPointError(f'Nonfinite alignment loss at {step}')
                # Same summed objective and random latents, one backward
                # through the identical trainable visual history.
                (target_loss + alignment_weighted).backward()
                del alignment_weighted
            else:
                target_loss.backward(retain_graph=reuse_target_visual)
                if log:
                    target_values = metrics(target_terms, target_recipe, target_scale)
                    target_total = target_loss.detach().item()
                    target_grad = grad_norm(trainable)
                    if update_source or args.source_data_free:
                        prior_grad = [None if p.grad is None else p.grad.detach().clone() for p in trainable]
                if args.source_data_free:
                    alignment = target_terms['alignment'] if reuse_target_visual else align_unmarked_batch(policy, teacher, target)
                    alignment_weighted = cfg['alignment_weight'] * alignment
                    if not alignment_weighted.isfinite():
                        raise FloatingPointError(f'Nonfinite alignment loss at {step}')
                    alignment_weighted.backward()
                    if log:
                        alignment_total = alignment_weighted.detach().item()
                        alignment_values = dict(raw=alignment.detach().item(), weighted=alignment_total,
                                                grad_norm=grad_norm(trainable, prior_grad))
                        del prior_grad
                    del alignment, alignment_weighted
            del target, target_loss, target_terms

            source_values, source_total, source_grad = {}, 0., 0.
            if update_source:
                source = batch_on(streams['source'], device)
                source_visual = None
                if source_cache is not None:
                    source_visual = source_cache.encode(source['images'], source['observations'],
                                                        streams['source'].current_indices())
                source_loss, terms, source_scale = policy_losses(
                    policy, encoder, source_d, ds['source'], source, 'base', step, source_recipe,
                    cfg['adversarial_warmup'], teacher, objective=bool(cfg['source_weight']),
                    source_visual=source_visual)
                weighted = cfg['source_weight'] * source_loss + cfg['alignment_weight'] * terms['alignment']
                if not weighted.isfinite():
                    raise FloatingPointError(f'Nonfinite source loss at {step}')
                weighted.backward()
                if log:
                    source_values = metrics(terms, source_recipe, source_scale,
                                            cfg['source_weight'], cfg['alignment_weight'])
                    source_total = weighted.detach().item()
                    source_grad = grad_norm(trainable, prior_grad)
                    del prior_grad
                del source, source_loss, terms, weighted

            norm = torch.nn.utils.clip_grad_norm_(trainable, 5, error_if_nonfinite=True)
            ge.step()
            if log:
                total_time = elapsed + time.monotonic() - started
                row = dict(step=step, seconds=total_time, loss=target_total + source_total + alignment_total,
                           target=target_values, source=source_values, target_grad_norm=target_grad,
                           source_grad_norm=source_grad, total_grad_norm=norm.item())
                if args.source_data_free:
                    row['alignment'] = alignment_values
                journal.write(json.dumps(row) + '\n')
                print(json.dumps(row), flush=True)
            if step % cfg['save_every'] == 0 or step == steps:
                if teacher is not None:
                    require(initial_teacher == fingerprint(teacher) and all(p.grad is None for p in teacher.parameters()),
                            'Frozen replay policy changed')
                checkpoint = policy.checkpoint(step, provenance)
                atomic_save(output / f'step_{step:06d}.pt', checkpoint)
                resume = dict(checkpoint, encoder=encoder.state_dict(), optimizer=ge.state_dict(),
                              **{role + '_d': model.state_dict() for role, model in discriminators.items()},
                              optimizer_d={role: opt.state_dict() for role, opt in ds.items()},
                              streams={role: stream.state_dict() for role, stream in streams.items()},
                              rng=torch.get_rng_state(), cuda_rng=(torch.cuda.get_rng_state(device) if device.type == 'cuda' else None),
                              seconds=elapsed + time.monotonic() - started)
                atomic_save(output / 'resume.pt', resume)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    checkpoint_path = output / f'step_{steps:06d}.pt'
    report = dict(complete=True, step=steps, seconds=elapsed + time.monotonic() - started, smoke=smoke,
                  source_demonstrations_processed=steps * streams['source'].batch if update_source else 0,
                  target_demonstrations_processed=steps * streams['target'].batch,
                  parameters_inference=sum(p.numel() for p in policy.parameters()),
                  parameters_trainable_ge=sum(p.numel() for p in trainable),
                  parameters_trainable_d={role: sum(p.numel() for group in opt.param_groups for p in group['params'])
                                         for role, opt in ds.items() if role == 'target' or cfg['source_weight']},
                  frozen_teacher_bytes=sum(p.numel() * p.element_size() for p in [*teacher.parameters(), *teacher.buffers()])
                  if teacher is not None else 0, extra_trainable_parameters_per_added_skill=0,
                  saved_projection_bytes_per_reserved_direction=policy.generator.config.style_dim * policy.subspaces.directions.element_size(),
                  frozen_teacher_fingerprint=initial_teacher, checkpoint_sha256=sha256(checkpoint_path),
                  checkpoint_bytes=checkpoint_path.stat().st_size,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
                  gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  torch_version=torch.__version__)
    if source_cache is not None:
        report['source_visual_cache'] = {'verified_original_base_only': True,
                                         'episodes_cached': int(source_cache.present.sum())}
    if reuse_target_visual:
        report['shared_target_views'] = 'same current-batch RGB tensor and trainable representation'
    if args.source_data_free:
        report.update(source_data_free=True, alignment_observations='target.images',
                      alignment_episode_draws=steps * streams['target'].batch,
                      source_objective_updates=0, target_objective_updates=steps)
    write_json(output / 'DONE.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
