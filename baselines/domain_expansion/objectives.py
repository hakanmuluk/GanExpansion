"""The existing masked BicycleGAN terms with projected latent generation."""
import torch
from torch.nn import functional as F

from cube_addons.losses import reconstruction
from visual_cube16.dataset import chunks
from visual_latent16.core import kl_loss

from .policy import rgb_for_task


def masked_mse(student, teacher, mask):
    return ((student - teacher).square() * mask[..., None]).sum() / (student.shape[-1] * mask.sum().clamp_min(1))


def prior_actions(policy, visual, task):
    code = torch.randn(len(visual), policy.generator.config.z_dim, device=visual.device, dtype=visual.dtype)
    return code, policy.generate(visual, code, task)


def replay_alignment(teacher, images, observations, code, prediction, mask, source_visual=None):
    with torch.no_grad():
        if source_visual is None:
            source_visual, _ = teacher.vision(images, valid_steps=observations)
        reference = teacher.generate(source_visual, code, 'base')
    return masked_mse(prediction, reference, mask)


def align_unmarked_batch(policy, teacher, batch):
    images, observations = batch['images'], batch['observations']
    _, mask = chunks(batch['actions'], batch['lengths'])
    visual, _ = policy.vision(images, valid_steps=observations)
    code, prediction = prior_actions(policy, visual, 'base')
    return replay_alignment(teacher, images, observations, code, prediction, mask)


def discriminate_step(discriminator, optimizer, visual, target, posterior, prior, mask, r1):
    discriminator.requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    real = target.detach().requires_grad_(r1)
    real_score = discriminator(visual.detach(), real, mask)
    fake = torch.cat((posterior.detach(), prior.detach()))
    fake_score = discriminator(visual.detach().repeat(2, 1), fake, mask.repeat(2, 1))
    loss = F.relu(1 - real_score).mean() + F.relu(1 + fake_score).mean()
    if r1:
        gradient, = torch.autograd.grad(real_score.sum(), real, create_graph=True)
        loss = loss + 8 * gradient.square().flatten(1).sum(1).mean()
    if not loss.isfinite():
        raise FloatingPointError('Nonfinite discriminator loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 5, error_if_nonfinite=True)
    optimizer.step()
    discriminator.requires_grad_(False)
    return loss.detach()


def policy_losses(policy, encoder, discriminator, optimizer_d, batch, task, step, recipe, warmup,
                 teacher=None, objective=True, source_visual=None, shared_target_teacher=None):
    images = rgb_for_task(task, batch['images'], batch.get('own_images'))
    actions, lengths, observations = batch['actions'], batch['lengths'], batch['observations']
    visual, _ = policy.vision(images, valid_steps=observations)
    target, mask = chunks(actions, lengths)
    zero = visual.new_zeros(())
    terms = {name: zero for name in ('reconstruction', 'latent_cycle', 'kl', 'adversarial', 'discriminator', 'alignment')}
    adv_scale = 0.
    if objective:
        repeated = visual.repeat_interleave(8, dim=1)
        mu, logvar = encoder(repeated, actions, lengths)
        noise = min(1., step / recipe.posterior_warmup) if recipe.posterior_noise_ramp else 1.
        posterior = mu + torch.randn_like(mu) * (logvar * .5).exp() * noise
        logits = policy.generate(visual, posterior, task, logits=True)
        rec = logits.tanh()
        terms['reconstruction'] = reconstruction(rec, target, mask * batch['loss_weights'][..., None],
                                                    logits, legacy=recipe.legacy_gripper)
        terms['kl'] = kl_loss(mu, logvar)
        adv_scale = recipe.adv * min(1., max(0., (step - warmup) / recipe.adversarial_ramp))
    prior = None
    if adv_scale or teacher is not None:
        code, prior = prior_actions(policy, visual, task)
    if adv_scale:
        valid = mask.flatten(0, 1).sum(-1) > 0
        state = visual.flatten(0, 1)[valid]
        posterior_valid, prior_valid, target_valid, mask_valid = [
            value.flatten(0, 1)[valid] for value in (rec, prior, target, mask)]
        terms['discriminator'] = discriminate_step(discriminator, optimizer_d, state, target_valid,
                                                    posterior_valid, prior_valid, mask_valid,
                                                    recipe.action_r1 and step % 16 == 0)
        terms['adversarial'] = -discriminator(state.repeat(2, 1), torch.cat((posterior_valid, prior_valid)),
                                              mask_valid.repeat(2, 1)).mean()
    if objective and step % recipe.cycle_every == 0:
        count = min(recipe.cycle_batch, len(actions))
        code_cycle = torch.randn_like(mu[:count])
        generated = policy.generate(visual[:count], code_cycle, task)
        executed = (generated[:, :, :1].expand(-1, -1, 8, -1) if recipe.cycle_execute == 1
                    else generated[:, :, :recipe.cycle_execute])
        synthetic = executed.reshape(count, actions.shape[1], actions.shape[-1])
        if recipe.binary_cycle_gripper:
            gripper = torch.where(synthetic[..., 4:] >= 0, 1., -1.)
            synthetic = torch.cat((synthetic[..., :4], gripper), dim=-1)
        recovered, _ = encoder(repeated[:count], synthetic, lengths[:count])
        terms['latent_cycle'] = (F.l1_loss(policy.project(recovered, task), policy.project(code_cycle, task))
                                 / policy.subspaces.cycle_scale)
    if teacher is not None:
        if task != 'base':
            raise ValueError('Replay alignment applies only on the base subspace')
        terms['alignment'] = replay_alignment(teacher, images, observations, code, prior, mask, source_visual)
    if shared_target_teacher is not None:
        # Object demonstrations can store marked and unmarked RGB as the
        # very same HDF5 dataset. Reuse this batch's student representation;
        # the frozen teacher still observes the original unmarked RGB online.
        code, prediction = prior_actions(policy, visual, 'base')
        terms['alignment'] = replay_alignment(shared_target_teacher, batch['images'],
                                               observations, code, prediction, mask)
    loss = (recipe.rec * terms['reconstruction'] + recipe.latent * terms['latent_cycle']
            + recipe.kl * terms['kl'] + adv_scale * terms['adversarial'])
    return loss, terms, adv_scale
