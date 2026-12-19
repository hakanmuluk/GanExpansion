"""Deploy one complete trained policy through the native RGB evaluators."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from baselines.domain_expansion.policy import rgb_for_task
from visual_latent16.models import load_base, fingerprint


@lru_cache(maxsize=2)
def load(checkpoint,device):
    model,saved=load_base(checkpoint,device)
    assert saved['info']['mode'] in ('finetune','scratch')
    model.eval().requires_grad_(False)
    return model,saved


class RolloutPolicy:
    def __init__(self,model,task,code,device):
        self.model,self.task,self.device=model,task,device
        self.bz=torch.as_tensor(code,device=device,dtype=torch.float32).reshape(1,16)
        self.base_hidden=None

    @torch.inference_mode()
    def predict(self,base_rgb,own_rgb):
        pixels=rgb_for_task(self.task,base_rgb,own_rgb)
        value=torch.as_tensor(pixels,device=self.device)
        assert value.dtype==torch.uint8 and tuple(value.shape)==(2,3,self.model.image_size,self.model.image_size)
        visual,self.base_hidden=self.model.vision(value[None,None],self.base_hidden)
        actions=self.model.generator(visual[:,0],self.bz)[0].clone()
        actions[:,4]=torch.where(actions[:,4]>=0,1.,-1.)
        return actions.cpu().numpy()


def build(*,task,base,checkpoint,device,base_z,skill_z):
    # Both target and Base evaluation load the SAME trained checkpoint.
    assert checkpoint and Path(base).resolve()==Path(checkpoint).resolve()
    model,saved=load(str(Path(checkpoint).resolve()),device)
    assert task=='base' or task==saved['info']['skill']
    return RolloutPolicy(model,task,base_z,device)


class TwoRoomAgent(RolloutPolicy):
    def __init__(self,checkpoint,task,device):
        model,self.saved=load(str(Path(checkpoint).resolve()),device)
        assert task=='base' or task==self.saved['info']['skill']
        super().__init__(model,task,np.zeros(16,np.float32),device)
        self.skill=model if task!='base' else None
        self.skill_hidden=None
        self.code=None
        self.initial_fingerprint=fingerprint(model)

    def predict(self,base_rgb,*,waypoint_rgb=None,keepout_rgb=None):
        own=waypoint_rgb if self.task=='waypoint' else keepout_rgb
        return super().predict(base_rgb,own)

    def verify(self):
        assert fingerprint(self.model)==self.initial_fingerprint
