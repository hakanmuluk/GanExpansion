"""Architecture, gating, gradient and serialization checks using the released Base."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from visual_latent16.models import (SkillPolicy, fingerprint, inference_checkpoint,
                                    load_base, load_skill, published_adapter_config)
from visual_latent16.waypoint_ablation import RANKS, build_policy, parameter_breakdown


BASE = os.environ.get('WAYPOINT_ABLATION_BASE')
REFERENCE = os.environ.get('WAYPOINT_ABLATION_REFERENCE')


@unittest.skipUnless(BASE and REFERENCE, 'Set WAYPOINT_ABLATION_BASE and WAYPOINT_ABLATION_REFERENCE')
class Correctness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.base, _ = load_base(BASE, 'cpu')
        cls.base.eval().requires_grad_(False)
        cls.frozen = fingerprint(cls.base.vision, cls.base.generator, cls.base.encoder)
        cls.config = replace(published_adapter_config('waypoint'), rank=32, new_z_dim=16, replace_base_latent=True)
        generator = torch.Generator().manual_seed(707)
        cls.vis = torch.randn(2, 128, generator=generator)
        cls.ctx = torch.randn(2, 128, generator=generator)
        cls.bz = torch.randn(2, 16, generator=generator)
        cls.nz = torch.randn(2, 16, generator=generator)
        cls.rgb = torch.randint(0, 256, (2, 1, 2, 3, 256, 256), dtype=torch.uint8, generator=generator)

    def policy(self, rank=32, mode='rank'):
        torch.manual_seed(44)
        return build_policy(self.base, replace(self.config, rank=rank), mode, True)

    def check_disabled(self, model):
        with torch.no_grad():
            expected = self.base.generator(self.vis, self.bz)
            got = model.actor(self.vis, self.bz, gate=0)
            self.assertTrue(torch.equal(expected, got))
            mixed = model.actor(self.vis, self.bz, self.nz, self.ctx, gate=torch.tensor([0, 1]))
            self.assertTrue(torch.equal(expected[0], mixed[0]))
        self.assertEqual(model.frozen_reference, self.frozen)
        model.assert_frozen()

    def test_full_rank32_matches_unmodified_constructor_and_checkpoint(self):
        torch.manual_seed(44)
        original = SkillPolicy(self.base, self.config, True, initialize_discriminator=True)
        candidate = self.policy()
        self.assertEqual(fingerprint(original), fingerprint(candidate))
        with torch.no_grad():
            self.assertTrue(torch.equal(original.actor(self.vis, self.bz, self.nz, self.ctx),
                                        candidate.actor(self.vis, self.bz, self.nz, self.ctx)))
        existing, saved = load_skill(REFERENCE, self.base)
        self.assertEqual(saved['step'], 3000)
        self.assertEqual(existing.actor.config, self.config)
        self.assertEqual(fingerprint(existing.base_vision, existing.actor.base, existing.actor.original_encoder), self.frozen)
        self.check_disabled(existing)

    def test_rank_sweep_retains_modulation_and_zero_rank_has_no_lora(self):
        expected_mods = None
        for rank in RANKS:
            model = self.policy(rank)
            counts = parameter_breakdown(model)
            if expected_mods is None:
                expected_mods = counts['modulation_total']
            self.assertEqual(counts['modulation_total'], expected_mods)
            self.assertEqual(counts['lora_total'], rank * (128 + 768 + 4 * 2 * 768 + 768 + 80))
            self.assertEqual(counts['all_trainable'], sum(p.numel() for p in model.parameters() if p.requires_grad))
            if rank == 0:
                self.assertIsNone(model.actor.input_lora)
                self.assertIsNone(model.actor.layer_lora)
                self.assertIsNone(model.actor.output_lora)
            self.check_disabled(model)

    def test_input_conditioning_observable_and_gradients(self):
        model = self.policy(mode='input_conditioning').train()
        actor = model.actor
        self.assertIsNone(actor.modulations)
        self.assertIsNone(actor.output_modulation)
        self.assertEqual(parameter_breakdown(model)['modulation_total'], 0)
        self.assertEqual(parameter_breakdown(model)['input_conditioning_projection'], 128 * 768 + 768)
        self.assertEqual(torch.count_nonzero(actor.input_projection.weight).item(), 0)
        with torch.no_grad():
            torch.testing.assert_close(actor(self.vis, self.bz, self.nz, self.ctx),
                                       self.base.generator(self.vis, self.nz), rtol=0, atol=2e-7)
        parameters = [p for name,p in model.named_parameters() if p.requires_grad and not name.startswith(('encoder.', 'discriminator.'))]
        optimizer = torch.optim.Adam(parameters, lr=5e-5, betas=(.5,.99))
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            context, _ = model.vision(self.rgb)
            actions = actor(self.vis, self.bz, self.nz, context[:,0])
            actions.square().mean().backward()
            self.assertIsNotNone(actor.input_projection.weight.grad)
            optimizer.step()
        for name, parameter in model.vision.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.vision.parameters()), 0.)
        with torch.no_grad():
            context, _ = model.vision(self.rgb)
            alternate, _ = model.vision(self.rgb.flip(0))
            a = actor(self.vis, self.bz, self.nz, context[:,0])
            b = actor(self.vis, self.bz, self.nz, alternate[:,0])
            self.assertGreater(float((a-b).abs().max()), 0.)
            c = actor(self.vis, self.bz, self.nz+1., context[:,0])
            self.assertGreater(float((a-c).abs().max()), 0.)
        self.check_disabled(model)

    def test_deterministic_invariance_and_no_unused_latent_network(self):
        model = self.policy(mode='deterministic')
        self.assertIsNone(model.encoder)
        self.assertIsNone(model.actor.mapping)
        self.assertEqual(model.actor.context[0].in_features, 256)
        with torch.no_grad():
            a = model.actor(self.vis, self.bz, self.nz, self.ctx)
            b = model.actor(self.vis, self.bz+9., self.nz-7., self.ctx)
            self.assertTrue(torch.equal(a,b))
            torch.testing.assert_close(a, self.base.generator(self.vis, torch.zeros_like(self.bz)),
                                       rtol=0, atol=2e-7)
        self.check_disabled(model)

    def test_roundtrip_and_discriminator_gradient(self):
        for mode, rank in [('rank',0),('input_conditioning',32),('deterministic',32)]:
            model = self.policy(rank, mode)
            with torch.no_grad():
                before = model.actor(self.vis, self.bz, self.nz, self.ctx).clone()
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'model.pt'
                torch.save(inference_checkpoint(model, 'waypoint', 0, {'image_size':256}), path)
                loaded, saved = load_skill(path, self.base)
                self.assertEqual(saved['info']['waypoint_ablation_mode'], mode)
                with torch.no_grad():
                    after = loaded.actor(self.vis, self.bz, self.nz, self.ctx)
                self.assertTrue(torch.equal(before,after))
                self.check_disabled(loaded)
            d = model.discriminator
            d.train().requires_grad_(True)
            mask = torch.ones(2, 16)
            hinge = torch.relu(1-d(self.vis,before,self.ctx,torch.zeros_like(self.bz),mask)).mean()
            hinge.backward()
            for name,param in d.named_parameters():
                self.assertIsNotNone(param.grad,name)
                self.assertTrue(torch.isfinite(param.grad).all(),name)
            self.assertEqual(fingerprint(self.base.vision,self.base.generator,self.base.encoder),self.frozen)


if __name__ == '__main__':
    unittest.main()
