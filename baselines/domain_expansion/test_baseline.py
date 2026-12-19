"""Correctness tests for projection, training gradients, and shared inference."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
import torch

from visual_cube.recipes import recipe_for
from visual_cube16.dataset import chunks
from visual_latent16.core import Discriminator, Generator, ModelConfig, TrajectoryEncoder
from visual_latent16.models import VisualMemory, fingerprint, load_base

from .model import SharedPolicy, Subspaces, factorize, load_policy
from .objectives import align_unmarked_batch, masked_mse, policy_losses
from .policy import RolloutPolicy, build
from .train import read
from .verify import CONFIG


def tiny():
    torch.manual_seed(69)
    config = ModelConfig(obs_dim=128, z_dim=4, style_dim=12, hidden=24, blocks=2, encoder_hidden=16)
    generator = Generator(config)
    subspaces = Subspaces.from_pretrained(generator, 2, 128, 1234)
    info = dict(image_size=16, view_count=2, visual_precision='legacy', full_fp32=True)
    return SharedPolicy(VisualMemory(), generator, subspaces, {'waypoint': 0, 'keepout': 1},
                        {'waypoint': 20., 'keepout': 10.}, info)


class Correctness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_subspaces_are_fixed_centered_and_orthogonal(self):
        policy = tiny()
        space = policy.subspaces
        singular, basis = factorize(policy.generator)
        self.assertTrue(bool((space.singular_values[:-1] >= space.singular_values[1:]).all()))
        torch.testing.assert_close(space.singular_values, singular.float())
        torch.testing.assert_close(space.directions, basis.flip(0)[:2].float())
        torch.testing.assert_close(space.directions @ space.directions.T, torch.eye(2), atol=1.e-6, rtol=0.)
        w = torch.randn(5, 12, requires_grad=True)
        projected = space(w)
        torch.testing.assert_close(space(projected), projected)
        torch.testing.assert_close((projected - space.mean) @ space.directions.T, torch.zeros(5, 2), atol=5.e-7, rtol=0.)
        torch.testing.assert_close((projected - w) @ basis[:-2].float().T, torch.zeros(5, 10), atol=5.e-7, rtol=0.)
        torch.testing.assert_close(space(w, 1, 20.) - projected, (20. * space.directions[1]).expand_as(w))
        projected.sum().backward()
        expected = torch.ones_like(w) - (torch.ones_like(w) @ space.directions.T) @ space.directions
        torch.testing.assert_close(w.grad, expected)
        again = Subspaces.from_pretrained(policy.generator, 2, 128, 1234)
        for key, value in space.state_dict().items():
            torch.testing.assert_close(value, again.state_dict()[key], rtol=0., atol=0.)

    def test_bypass_and_causal_forward(self):
        policy = tiny().eval()
        code = torch.randn(1, 4)
        observation = torch.randint(0, 256, (1, 2, 2, 3, 16, 16), dtype=torch.uint8)
        dense, _ = policy.vision(observation)
        first, hidden = policy.vision(observation[:, :1])
        next_frame, _ = policy.vision(observation[:, 1:], hidden)
        torch.testing.assert_close(torch.cat((first, next_frame), dim=1), dense, atol=1.e-5, rtol=1.e-5)
        legacy = policy.generator(dense, code[:, None].expand(-1, dense.shape[1], -1))
        torch.testing.assert_close(policy.generate(dense, code, 'base', project=False), legacy, rtol=0., atol=0.)

    def test_both_domains_update_shared_weights_and_teacher_is_invariant(self):
        student = tiny()
        teacher = deepcopy(student).eval().requires_grad_(False)
        teacher_hash = fingerprint(teacher)
        config = student.generator.config
        encoder = TrajectoryEncoder(config)
        discriminators = {task: Discriminator(config) for task in ('base', 'waypoint')}
        d_optim = {task: torch.optim.Adam(module.parameters(), lr=1.e-4)
                   for task, module in discriminators.items()}
        params = [p for module in (student, encoder) for p in module.parameters() if p.requires_grad]
        ge = torch.optim.Adam(params, lr=1.e-4)
        batch = dict(images=torch.randint(0, 256, (2, 30, 2, 3, 16, 16), dtype=torch.uint8),
                     own_images=torch.randint(0, 256, (2, 30, 2, 3, 16, 16), dtype=torch.uint8),
                     actions=torch.rand(2, 240, 5) * 2 - 1., lengths=torch.tensor([13, 19]),
                     observations=torch.tensor([2, 3]), loss_weights=torch.ones(2, 30))
        before = fingerprint(student.generator.blocks, student.vision)
        for task in ('waypoint', 'base'):
            ge.zero_grad(set_to_none=True)
            loss, terms, _ = policy_losses(student, encoder, discriminators[task], d_optim[task], batch,
                                            task, 16, recipe_for(task, 'published'), 0,
                                            teacher=teacher if task == 'base' else None)
            self.assertTrue(bool(loss.isfinite() and terms['discriminator'].isfinite()))
            (loss + 10 * terms['alignment']).backward()
            self.assertGreater(student.generator.blocks[0].style.weight.grad.norm().item(), 0.)
            self.assertGreater(student.vision.cnn[0].weight.grad.norm().item(), 0.)
            self.assertTrue(all(p.grad is None for p in student.generator.mapping.parameters()))
            ge.step()
        self.assertNotEqual(before, fingerprint(student.generator.blocks, student.vision))
        self.assertEqual(teacher_hash, fingerprint(teacher))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertFalse(any('lora' in key.lower() or 'adapter' in key.lower() for key in student.state_dict()))

    def test_alignment_uses_only_the_paired_unmarked_histories(self):
        student = tiny()
        teacher = deepcopy(student).eval().requires_grad_(False)
        teacher_hash = fingerprint(teacher)
        with torch.no_grad():
            student.generator.to_actions.bias.add_(0.1)
        batch = dict(images=torch.randint(0, 256, (2, 30, 2, 3, 16, 16), dtype=torch.uint8),
                     own_images=torch.zeros(2, 30, 2, 3, 16, 16, dtype=torch.uint8),
                     actions=torch.zeros(2, 240, 5), lengths=torch.tensor([13, 19]),
                     observations=torch.tensor([2, 3]))
        with (mock.patch.object(student.vision, 'forward', wraps=student.vision.forward) as student_vision,
              mock.patch.object(teacher.vision, 'forward', wraps=teacher.vision.forward) as teacher_vision,
              mock.patch.object(student, 'generate', wraps=student.generate) as student_generate,
              mock.patch.object(teacher, 'generate', wraps=teacher.generate) as teacher_generate):
            torch.manual_seed(104)
            loss = align_unmarked_batch(student, teacher, batch)
            for vision in (student_vision, teacher_vision):
                self.assertIs(vision.call_args.args[0], batch['images'])
                self.assertIs(vision.call_args.kwargs['valid_steps'], batch['observations'])
            x, z, task = student_generate.call_args.args
            reference, teacher_z, teacher_task = teacher_generate.call_args.args
            self.assertEqual((task, teacher_task), ('base', 'base'))
            self.assertIs(z, teacher_z)
            _, mask = chunks(batch['actions'], batch['lengths'])
            with torch.no_grad():
                expected = masked_mse(student.generate(x, z, task),
                                      teacher.generate(reference, z, teacher_task), mask)
            torch.testing.assert_close(loss, expected, rtol=0., atol=0.)
        self.assertGreater(loss.item(), 0.)
        torch.manual_seed(104)
        altered = dict(batch, own_images=torch.ones_like(batch['own_images']), actions=torch.ones_like(batch['actions']))
        torch.testing.assert_close(align_unmarked_batch(student, teacher, altered), loss, rtol=0., atol=0.)
        loss.backward()
        self.assertGreater(student.generator.blocks[0].style.weight.grad.norm().item(), 0.)
        self.assertGreater(student.vision.cnn[0].weight.grad.norm().item(), 0.)
        self.assertEqual(teacher_hash, fingerprint(teacher))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_chunk_masks_exclude_padding(self):
        target, mask = chunks(torch.zeros(2, 240, 5), torch.tensor([4, 9]))
        clean = torch.ones_like(target)
        dirty = clean.masked_fill(~mask.bool()[..., None], 123.)
        torch.testing.assert_close(masked_mse(dirty, target, mask), torch.tensor(1.))
        self.assertEqual(mask[0].sum().item(), 4)
        self.assertEqual(mask[1].sum().item(), 10)

    def test_deployment_round_trip_without_teacher_and_no_private_latent(self):
        model = tiny().eval()
        rng = np.random.default_rng(19)
        rgb = rng.integers(0, 256, (2, 3, 16, 16), dtype=np.uint8)
        marked = rng.integers(0, 256, (2, 3, 16, 16), dtype=np.uint8)
        code = rng.standard_normal(4).astype(np.float32)
        with TemporaryDirectory() as path:
            checkpoint = Path(path) / 'shared.pt'
            torch.save(model.checkpoint(1, {}), checkpoint)
            restored, payload = load_policy(checkpoint)
            self.assertEqual(restored.assignments, {'waypoint': 0, 'keepout': 1})
            self.assertNotIn('teacher', payload)
            for task in ('base', 'waypoint'):
                original = RolloutPolicy(model, task, code, 'cpu')
                a = build(task=task, base='/nonexistent/teacher', checkpoint=checkpoint,
                          device='cpu', base_z=code, skill_z=object())
                for _ in range(2):
                    prediction = a.predict(rgb, marked)
                    self.assertEqual(prediction.shape, (16, 5))
                    self.assertTrue(np.array_equal(original.predict(rgb, marked), prediction))

    @unittest.skipUnless(os.environ.get('DOMAIN_EXPANSION_BASE'), 'Requires the exact released Cube checkpoint')
    def test_real_pretrained_policy_bypass(self):
        source, _ = load_base(os.environ['DOMAIN_EXPANSION_BASE'])
        scheme = read(CONFIG)
        subspaces = Subspaces.from_pretrained(source.generator, 1, 256, scheme['mean_seed'])
        wrapped = SharedPolicy(source.vision, source.generator, subspaces, scheme['assignments'], scheme['shifts'], {})
        visual, code = torch.randn(4, 128), torch.randn(4, 16)
        torch.testing.assert_close(source.generator(visual, code), wrapped.generate(visual, code, 'base', project=False),
                                   rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
