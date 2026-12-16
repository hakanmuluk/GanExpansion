"""Learn latent coordinates from RGB/action data; independent frozen-base skills.

The published reconstruction/KL/GAN/cycle/preservation family is retained.
Teacher-code regression, code-label reconstruction and the labelled-pair loss
are removed because demonstrations do not supervise latent coordinates.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import os
import random
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.nn import functional as F
from visual_latent16.models import (BasePolicy, SkillPolicy, load_base,
    published_adapter_config, checkpoint_info, BASE_FORMAT, SKILL_FORMAT)
from visual_latent16.core import kl_loss
from cube_addons.losses import reconstruction
from visual_cube.recipes import recipe_for
from visual_cube.objectives import preserve, prefix_mse
from .batchstream import BatchStream
from .dataset import Episodes, FeedbackEpisodes, SkillGridEpisodes, chunks


def logits(generator, visual, latent):
    config = generator.config
    leading = visual.shape[:-1]
    hidden = F.leaky_relu(generator.state_input(generator.normalize(visual).reshape(-1, config.obs_dim)), .2)
    code = latent.reshape(-1, config.z_dim)
    assert not config.route_feature
    style = generator.mapping(code)
    for block in generator.blocks:
        hidden = block(hidden, style)
    return generator.to_actions(hidden).reshape(*leading, config.horizon, config.action_dim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--task', choices=['base', 'keepout', 'waypoint', 'tshape', 'pushbox'], required=True)
    parser.add_argument('--base')
    parser.add_argument('--resume')
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--grid-batch', type=int, default=2)
    parser.add_argument('--lr', type=float, default=.00005)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--skill-grid')
    parser.add_argument('--feedback')
    parser.add_argument('--transport-labels')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    task = args.task
    recipe_task = 'waypoint' if task in ['tshape', 'pushbox'] else task
    cfg = recipe_for(recipe_task, 'published')
    device = args.device
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'latest.pt').exists() and not args.resume:
        parser.error('Existing run requires an explicit full resume checkpoint')
    if task == 'base':
        if args.base or args.skill_grid or args.transport_labels:
            parser.error('Base training uses unmarked RGB/action demonstrations only')
        model = BasePolicy('fine', True, action_dim=5, view_count=2, z_dim=16).to(device)
    else:
        if not args.base:
            parser.error('An independent skill requires its exact frozen 16D base')
        base, base_checkpoint = load_base(args.base, device)
        assert base_checkpoint['info']['live_discriminator_saved']
        assert base.config.z_dim == 16 and not base.config.route_feature
        model = SkillPolicy(base, published_adapter_config(recipe_task), True, initialize_discriminator=True).to(device)
        assert not model.actor.config.sign_feature
    dataset = Episodes(args.data, task, args.transport_labels)
    if task != 'base':
        assert dataset.image_size == base_checkpoint['info']['image_size']
    batches = BatchStream(dataset, args.batch, args.seed + 202)
    feedback = FeedbackEpisodes(args.feedback) if args.feedback else None
    if feedback is not None:
        assert task == 'base' and feedback.image_size == dataset.image_size
    feedback_batches = BatchStream(feedback, args.batch, args.seed + 204) if feedback else None
    grid = SkillGridEpisodes(args.skill_grid, task) if args.skill_grid else None
    if grid is not None:
        assert task != 'base' and grid.image_size == dataset.image_size
    grid_batches = BatchStream(grid, args.grid_batch, args.seed + 203) if grid else None
    discriminator = model.discriminator
    ge = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('discriminator.')]
    optimizer = torch.optim.Adam(ge, lr=args.lr, betas=(.5, .99))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr * .5, betas=(.5, .99))
    ema = deepcopy(model).eval().requires_grad_(False)
    info = checkpoint_info(model, dict(
        image_size=dataset.image_size, args=vars(args), episodes=len(dataset),
        parameters=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in ge),
        training_recipe='unlabelled16_published_family_v1', source_recipe=recipe_task,
        retained_loss_recipe={key: value for key, value in cfg.dictionary().items() if key not in ['known', 'label', 'counterfactual']},
        removed_supervised_terms=dict(known_code_reconstruction=cfg.known, teacher_code_label=cfg.label, labelled_counterfactual=cfg.counterfactual),
        teacher_code_fields_read=False, latent_semantics='Learned jointly from RGB/actions; no assigned coordinates',
        base_code_for_skill='Detached mean of the exact frozen base posterior on unmarked RGB and demonstration actions; training only',
        pixel_inputs_only=True, full_fp32=True, visual_precision='fine', live_discriminator_saved=True,
        selection_weights='raw skill' if cfg.raw_skill_inference else 'EMA visual/action generator',
        encoder_layer_masks=task != 'base', adapter_config=None if task == 'base' else asdict(model.actor.config),
        freeze_skill_vision=False, frozen_reference=getattr(model, 'frozen_reference', None),
        skill_grid_queries=len(grid) if grid else 0, feedback_episodes=len(feedback) if feedback else 0))
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        assert checkpoint['format'] == (BASE_FORMAT if task == 'base' else SKILL_FORMAT)
        assert checkpoint['task'] == task and checkpoint['info']['z_dim'] == 16
        assert checkpoint['info']['training_recipe'] == info['training_recipe']
        assert checkpoint['info']['episodes'] == len(dataset)
        if task != 'base':
            assert checkpoint['info']['frozen_reference'] == model.frozen_reference
        model.load_state_dict(checkpoint['raw_model'])
        ema.load_state_dict(checkpoint['ema_model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        optimizer_d.load_state_dict(checkpoint['optimizer_d'])
        batches.load_state_dict(checkpoint['batches'])
        if grid_batches is not None:
            grid_batches.load_state_dict(checkpoint['grid_batches'])
        if feedback_batches is not None:
            feedback_batches.load_state_dict(checkpoint['feedback_batches'])
        random.setstate(checkpoint['python_rng'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
        start = checkpoint['step']
    (run / 'config.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)

    def save(step):
        ema.discriminator.load_state_dict(model.discriminator.state_dict())
        ema.encoder.load_state_dict(model.encoder.state_dict())
        if task != 'base':
            model.assert_frozen()
            ema.assert_frozen()
        selected = model if cfg.raw_skill_inference else ema
        checkpoint = dict(format=BASE_FORMAT if task == 'base' else SKILL_FORMAT,
            task=task, step=step, model=selected.state_dict(), raw_model=model.state_dict(),
            ema_model=ema.state_dict(), optimizer=optimizer.state_dict(), optimizer_d=optimizer_d.state_dict(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            python_rng=random.getstate(), batches=batches.state_dict(),
            grid_batches=grid_batches.state_dict() if grid_batches else None,
            feedback_batches=feedback_batches.state_dict() if feedback_batches else None, info=info)
        temporary = run / 'latest.tmp.pt'
        torch.save(checkpoint, temporary)
        temporary.replace(run / 'latest.pt')
        inference = {key: checkpoint[key] for key in ['format', 'task', 'step', 'model', 'info']}
        temporary = run / 'inference.tmp.pt'
        torch.save(inference, temporary)
        temporary.replace(run / 'inference.pt')
        torch.save(inference, run / f'step_{step:06d}.pt')

    started = time.time()
    with (run / 'train.jsonl').open('a', buffering=1) as log:
        for step in range(start + 1, args.steps + 1):
            batch = {key: value.to(device) for key, value in next(batches).items()}
            assert not {'base_z', 'private_z'} & set(batch)
            model.train()
            discriminator.requires_grad_(True)
            actions, lengths = batch['actions'], batch['lengths']
            target, mask = chunks(actions, lengths)
            expand = lambda code: code[:, None].expand(-1, 30, -1)
            if task == 'base':
                visual, _ = model.vision(batch['images'], valid_steps=batch['observations'])
                context = None
                base_code = visual.new_zeros((len(visual), 16))  # Not a model input in the base branch.
            else:
                with torch.no_grad():
                    visual, _ = model.base_vision(batch['images'], valid_steps=batch['observations'])
                    base_code, _ = model.actor.original_encoder(visual.repeat_interleave(8, 1), actions, lengths)
                context, _ = model.vision(batch['own_images'], valid_steps=batch['observations'])
            repeated = visual.repeat_interleave(8, 1)
            repeated_context = context.repeat_interleave(8, 1) if context is not None else None

            def encode(sequence, count=None):
                count = len(actions) if count is None else count
                if context is None:
                    return model.encoder(repeated[:count], sequence, lengths[:count])
                return model.encoder(repeated[:count], sequence, repeated_context[:count], base_code[:count], lengths[:count])

            def generate(code, count=None):
                count = len(actions) if count is None else count
                if context is None:
                    output = logits(model.generator, visual[:count], expand(code))
                    return output.tanh(), output
                return model.actor(visual[:count], expand(base_code[:count]), expand(code), context[:count], return_logits=True)

            mu, logvar = encode(actions)
            noise_scale = min(1., step / cfg.posterior_warmup) if cfg.posterior_noise_ramp else 1.
            posterior = mu + torch.randn_like(mu) * (.5 * logvar).exp() * noise_scale
            rec, rec_logits = generate(posterior)
            prior = torch.randn_like(mu)
            generated_prior, _ = generate(prior)
            flat = lambda value: value.flatten(0, 1)
            discriminate = lambda v, a, c, z, m: discriminator(v, a, m) if c is None else discriminator(v, a, c, z, m)
            valid = flat(mask).sum(-1) > 0
            value = flat(visual).detach()[valid]
            own = flat(context).detach()[valid] if context is not None else None
            bz = flat(expand(base_code))[valid]
            valid_mask = flat(mask)[valid]
            adv_scale = cfg.adv * min(1., max(0., (step - args.warmup) / cfg.adversarial_ramp))
            d_loss = visual.new_zeros(())
            if adv_scale:
                optimizer_d.zero_grad(set_to_none=True)
                real = flat(target).detach()[valid].requires_grad_(cfg.action_r1 and step % 16 == 0)
                fake = torch.cat([flat(rec.detach())[valid], flat(generated_prior.detach())[valid]])
                d_loss = F.relu(1 - discriminate(value, real, own, bz, valid_mask)).mean()
                d_loss = d_loss + F.relu(1 + discriminate(value.repeat(2, 1), fake, None if own is None else own.repeat(2, 1), bz.repeat(2, 1), valid_mask.repeat(2, 1))).mean()
                if cfg.action_r1 and step % 16 == 0:
                    gradient = torch.autograd.grad(discriminate(value, real, own, bz, valid_mask).sum(), real, create_graph=True)[0]
                    d_loss = d_loss + 8 * gradient.square().flatten(1).sum(1).mean()
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 5)
                optimizer_d.step()
            discriminator.requires_grad_(False)
            optimizer.zero_grad(set_to_none=True)
            rec_loss = reconstruction(rec, target, mask * batch['loss_weights'][..., None], rec_logits, legacy=cfg.legacy_gripper)
            cycle = visual.new_zeros(())
            if step % cfg.cycle_every == 0:
                count = min(cfg.cycle_batch, len(actions))
                code = torch.randn_like(mu[:count])
                generated = generate(code, count)[0]
                synthetic = (generated[:, :, :1].expand(-1, -1, 8, -1) if cfg.cycle_execute == 1 else generated[:, :, :8]).reshape(count, 240, 5)
                if cfg.binary_cycle_gripper:
                    synthetic = torch.cat([synthetic[..., :4], torch.where(synthetic[..., 4:] >= 0, 1., -1.)], -1)
                recovered, _ = encode(synthetic, count)
                cycle = F.l1_loss(recovered, code)
            kl = kl_loss(mu, logvar)
            adversarial = -discriminate(flat(visual)[valid].repeat(2, 1), torch.cat([flat(rec)[valid], flat(generated_prior)[valid]]), None if context is None else flat(context)[valid].repeat(2, 1), bz.repeat(2, 1), valid_mask.repeat(2, 1)).mean() if adv_scale else visual.new_zeros(())
            preservation = visual.new_zeros(())
            if task != 'base':
                with torch.no_grad():
                    reference = model.actor.base(visual, expand(base_code))
                preservation = preserve(rec, generated_prior, reference, mask)
            loss = cfg.rec * rec_loss + cfg.latent * cycle + cfg.kl * kl + adv_scale * adversarial + cfg.keep * preservation
            feedback_loss = visual.new_zeros(())
            prefix = visual.new_zeros(())
            # Feedback remains action supervision. Its teacher codes are never
            # read: each target window gets a learned training-only posterior.
            feedback_batch = next(grid_batches) if grid_batches else (next(feedback_batches) if feedback_batches else None)
            if feedback_batch is not None:
                fb = {key: value.to(device) for key, value in feedback_batch.items()}
                n = fb['observations']
                indices = torch.arange(len(n), device=device)
                if context is None:
                    fv, _ = model.vision(fb['images'], valid_steps=n)
                    windows, fm = fb['targets'], fb['mask']
                    valid_rows = fm.sum(-1) > 0
                    fvis = fv[valid_rows]
                    targets, fmask = windows[valid_rows], fm[valid_rows]
                    posterior_mu, _ = model.encoder(fvis[:, None].expand(-1, 16, -1), targets, fmask.sum(-1).long())
                    output = logits(model.generator, fvis, posterior_mu)
                    feedback_loss = reconstruction(output.tanh(), targets, fmask, output, legacy=cfg.legacy_gripper)
                else:
                    with torch.no_grad():
                        fv, _ = model.base_vision(fb['images'], valid_steps=n)
                    fc, _ = model.vision(fb['own_images'], valid_steps=n)
                    fvis = fv[indices, n - 1][:, None].expand(-1, 18, -1).reshape(-1, 128)
                    fown = fc[indices, n - 1][:, None].expand(-1, 18, -1).reshape(-1, 128)
                    targets, fmask = fb['targets'].reshape(-1, 16, 5), fb['mask'].reshape(-1, 16)
                    keep = fmask.sum(-1) > 0
                    fvis, fown, targets, fmask = fvis[keep], fown[keep], targets[keep], fmask[keep]
                    flength = fmask.sum(-1).long()
                    with torch.no_grad():
                        fbase, _ = model.actor.original_encoder(fvis[:, None].expand(-1, 16, -1), targets, flength)
                    fprivate, _ = model.encoder(fvis[:, None].expand(-1, 16, -1), targets, fown[:, None].expand(-1, 16, -1), fbase, flength)
                    predicted, output = model.actor(fvis, fbase, fprivate, fown, return_logits=True)
                    feedback_loss = reconstruction(predicted, targets, fmask, output, legacy=cfg.legacy_gripper)
                    prefix = prefix_mse(predicted, targets, fmask, 8)
                loss = loss + cfg.feedback * feedback_loss + cfg.prefix * prefix
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            loss.backward()
            if cfg.separate_clip:
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 5)
                torch.nn.utils.clip_grad_norm_([p for name, p in model.named_parameters() if p.requires_grad and not name.startswith(('encoder.', 'discriminator.'))], 5)
            else:
                torch.nn.utils.clip_grad_norm_(ge, 5)
            optimizer.step()
            with torch.no_grad():
                live = dict(model.named_parameters())
                for name, parameter in ema.named_parameters():
                    if live[name].requires_grad:
                        parameter.lerp_(live[name], .01 if step > 200 else .1)
            if step % 25 == 0 or step == args.steps:
                row = dict(step=step, seconds=time.time() - started, episodes=len(dataset),
                    loss=float(loss.detach()), rec=float(rec_loss.detach()), latent=float(cycle.detach()),
                    kl=float(kl.detach()), adv=float(adversarial.detach()), D=float(d_loss.detach()),
                    preservation=float(preservation.detach()), feedback=float(feedback_loss.detach()), prefix=float(prefix.detach()),
                    posterior_mean_abs=float(mu.detach().abs().mean()), posterior_logvar_mean=float(logvar.detach().mean()))
                log.write(json.dumps(row) + '\n')
                (run / 'PROGRESS.json').write_text(json.dumps(row, indent=2))
                print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    (run / 'DONE.json').write_text(json.dumps(dict(complete=True, step=args.steps,
        seconds=time.time() - started, training_complete_not_evaluation_pass=True)))


if __name__ == '__main__':
    main()
