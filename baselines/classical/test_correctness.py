"""Small native-architecture tests; full real-data smoke runs are separate."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import unittest

import h5py
import numpy as np
import torch

from visual_cube16.dataset import Episodes
from visual_latent16.models import load_base, fingerprint
from .model import initialize, architecture, counts
from .objective import objective
from .policy import RolloutPolicy
from .train import gradients, setup


class ClassicalTests(unittest.TestCase):
    def setUp(self):
        setup(43)

    def test_scratch_has_no_pretrained_initialization_and_same_counts(self):
        with patch('baselines.classical.model.load_base',side_effect=AssertionError('Pretraining loaded')):
            scratch=initialize('scratch',None,'cpu')
        for env in ('CUBE_BASE','TWOROOM_BASE'):
            if env not in os.environ:
                self.fail(f'Set {env} to the released Base path')
            reference,_=load_base(os.environ[env],'cpu')
            fine=initialize('finetune',os.environ[env],'cpu')
            self.assertEqual(architecture(scratch),architecture(reference))
            self.assertEqual(counts(scratch),counts(reference))
            self.assertEqual(fingerprint(fine),fingerprint(reference))
            for name in ('vision','generator','encoder','discriminator'):
                self.assertNotEqual(fingerprint(getattr(scratch,name)),fingerprint(getattr(reference,name)))
            image=torch.randint(0,256,(1,1,2,3,32,32),dtype=torch.uint8)
            z=torch.randn(1,16)
            with torch.no_grad():
                a,_=fine.eval()(image,z)
                b,_=reference.eval()(image,z)
            self.assertTrue(torch.equal(a,b))

    def test_marked_only_matches_existing_loader(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'keepout/train'
            folder.mkdir(parents=True)
            with h5py.File(folder/'0.h5','w') as stream:
                ep=stream.create_group('episode')
                ep.attrs['success']=True
                ep.create_dataset('images',data=np.zeros((2,2,3,32,32),np.uint8))
                ep.create_dataset('own_images',data=np.ones((2,2,3,32,32),np.uint8))
                ep.create_dataset('actions',data=np.ones((16,5),np.float32))
            paired=Episodes(root,'keepout')[0]
            marked=Episodes(root,'keepout',rgb_stream='marked')[0]
            self.assertTrue(torch.equal(paired['own_images'],marked['images']))
            for key in ('actions','loss_weights','lengths','observations'):
                self.assertTrue(torch.equal(paired[key],marked[key]))

    def test_gradients_and_round_trip(self):
        model=initialize('scratch',None,'cpu')
        ge=[p for n,p in model.named_parameters() if not n.startswith('discriminator.')]
        opt=torch.optim.Adam(ge,lr=5e-5,betas=(.5,.99))
        dopt=torch.optim.Adam(model.discriminator.parameters(),lr=2.5e-5,betas=(.5,.99))
        lengths=torch.tensor([16,24])
        actions=torch.rand(2,240,5)*2-1
        images=torch.randint(0,256,(2,30,2,3,32,32),dtype=torch.uint8)
        batch=dict(images=images,actions=actions,lengths=lengths,
                   observations=lengths//8,loss_weights=torch.ones(2,30))
        start=fingerprint(model)
        loss,terms=objective(model,dopt,batch,512,500)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(len(gradients(model,True)),10)
        opt.step()
        self.assertNotEqual(start,fingerprint(model))
        with TemporaryDirectory() as tmp:
            state=Path(tmp)/'test.pt'
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),D=dopt.state_dict(),
                            cpu_rng=torch.get_rng_state()),state)
            saved=torch.load(state,weights_only=True)
            restored=initialize('scratch',None,'cpu')
            restored.load_state_dict(saved['model'])
            self.assertEqual(fingerprint(model),fingerprint(restored))
            image=torch.randint(0,256,(1,1,2,3,32,32),dtype=torch.uint8)
            z=torch.randn(1,16)
            with torch.no_grad():
                a,_=model.eval()(image,z)
                b,_=restored.eval()(image,z)
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(tuple(a.shape),(1,1,16,5))

    def test_rollout_observation_selection_and_gripper(self):
        model=initialize('scratch',None,'cpu').eval()
        model.image_size=32
        base=np.zeros((2,3,32,32),np.uint8)
        marked=np.ones_like(base)*235
        z=np.random.default_rng(8).standard_normal(16).astype(np.float32)
        expected=RolloutPolicy(model,'base',z,'cpu').predict(marked,None)
        skill=RolloutPolicy(model,'keepout',z,'cpu').predict(base,marked)
        np.testing.assert_array_equal(expected,skill)
        self.assertEqual(skill.shape,(16,5))
        self.assertTrue(np.isin(skill[:,4],[-1.,1.]).all())


if __name__=='__main__':
    unittest.main()
