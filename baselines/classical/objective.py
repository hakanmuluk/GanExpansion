"""Native Base BicycleGAN objective on the verified marked target histories."""
import torch
from torch.nn import functional as F

from baselines.domain_expansion.objectives import discriminate_step
from cube_addons.losses import reconstruction
from visual_cube.recipes import recipe_for
from visual_cube16.dataset import chunks
from visual_cube16.train import logits
from visual_latent16.core import kl_loss


RECIPE = recipe_for('base', 'published')


def objective(model, optimizer_d, batch, step, warmup):
    recipe = RECIPE
    actions, lengths = batch['actions'], batch['lengths']
    visual, _ = model.vision(batch['images'], valid_steps=batch['observations'])
    repeated = visual.repeat_interleave(8, 1)
    target, mask = chunks(actions, lengths)
    mu, logvar = model.encoder(repeated, actions, lengths)
    noise = min(1., step / recipe.posterior_warmup)
    posterior = mu + torch.randn_like(mu) * (logvar * .5).exp() * noise

    def generate(code, count):
        output = logits(model.generator, visual[:count], code[:,None].expand(-1, visual.shape[1], -1))
        return output.tanh(), output

    rec, raw = generate(posterior, len(actions))
    rec_loss = reconstruction(rec, target, mask * batch['loss_weights'][...,None],
                              raw, legacy=recipe.legacy_gripper)
    prior_code = torch.randn_like(mu)
    adv_scale = recipe.adv * min(1., max(0., (step-warmup)/recipe.adversarial_ramp))
    d_loss = adversarial = visual.new_zeros(())
    if adv_scale:
        prior, _ = generate(prior_code, len(actions))
        valid = mask.flatten(0,1).sum(-1)>0
        state = visual.flatten(0,1)[valid]
        rec_valid, prior_valid, target_valid, valid_mask = [
            x.flatten(0,1)[valid] for x in (rec,prior,target,mask)]
        d_loss = discriminate_step(model.discriminator, optimizer_d, state, target_valid,
                                   rec_valid, prior_valid, valid_mask, recipe.action_r1 and step%16==0)
        adversarial = -model.discriminator(state.repeat(2,1),
            torch.cat((rec_valid,prior_valid)), valid_mask.repeat(2,1)).mean()
    else:
        model.discriminator.requires_grad_(False)
    cycle = visual.new_zeros(())
    if step % recipe.cycle_every == 0:
        count = min(recipe.cycle_batch, len(actions))
        code = torch.randn_like(mu[:count])
        generated, _ = generate(code,count)
        # The native published Base trainer repeats the first action eight
        # times in its training-only latent reconstruction.
        synthetic = generated[:,:,:1].expand(-1,-1,8,-1).reshape(count,240,5)
        recovered, _ = model.encoder(repeated[:count], synthetic, lengths[:count])
        cycle = F.l1_loss(recovered,code)
    kl = kl_loss(mu,logvar)
    loss = recipe.rec*rec_loss + recipe.latent*cycle + recipe.kl*kl + adv_scale*adversarial
    return loss, dict(rec=rec_loss,latent=cycle,kl=kl,adv=adversarial,D=d_loss,
                      posterior_mean_abs=mu.abs().mean(),posterior_logvar_mean=logvar.mean())
