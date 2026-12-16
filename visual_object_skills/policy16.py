"""Learned16 unlabelled model deployment with checkpoint-defined skill codes.

No coordinate meanings, sign constraints, fixed speed, label targets or padding.
The new shared checkpoint loader strictly rejects legacy 2D checkpoints.
"""
import numpy as np,torch
from visual_latent16.models import load_base,load_skill,fingerprint
from independent_composition.inference_guard import tripwires
class Agent16:
 def __init__(self,base,checkpoint,base_z,private_z,device='cuda'):
  self.device=device;self.base,self.meta=load_base(base,device,expected_z_dim=16);self.base.eval().requires_grad_(False);self.skill=None;self.base_reference=fingerprint(self.base.vision,self.base.generator,self.base.encoder)
  self.alternate_skill_camera = None
  self.goal_marker_only = False
  if checkpoint:
   self.skill,saved=load_skill(checkpoint,self.base,device);self.skill.eval().requires_grad_(False)
   self.alternate_skill_camera = saved['info'].get('alternate_skill_camera')
   self.goal_marker_only = saved['info'].get('goal_marker_only', False)
  self.skill_z_dim=self.skill.actor.config.new_z_dim if self.skill else 1
  self.size=self.meta['info']['image_size']
  self.reset(base_z,private_z)
 def reset(self,base_z,private_z):
  self.bz=torch.as_tensor(base_z,dtype=torch.float32,device=self.device).reshape(1,16)
  self.uz=torch.as_tensor(private_z,dtype=torch.float32,device=self.device).reshape(1,self.skill_z_dim)
  self.hidden=[None,None]
 def rgb_tensor(self,rgb):
  if np.asarray(rgb).dtype!=np.uint8 or np.asarray(rgb).shape!=(2,3,self.size,self.size):raise ValueError('Expected two actual RGB cameras')
  return torch.as_tensor(rgb,device=self.device)[None,None]
 def predict(self,rgb,*,skill_rgb=None):
  x=self.rgb_tensor(rgb)
  with tripwires(),torch.no_grad():
   v,self.hidden[0]=self.base.vision(x,self.hidden[0]);v=v[:,0]
   if self.skill is None:a=self.base.generator(v,self.bz)
   else:
    if self.alternate_skill_camera is not None and skill_rgb is None:
     raise ValueError('This adapter requires its calibrated alternate RGB view')
    own=x if skill_rgb is None else self.rgb_tensor(skill_rgb)
    c,self.hidden[1]=self.skill.vision(own,self.hidden[1]);a=self.skill.actor(v,self.bz,self.uz,c[:,0])
  out=a[0].cpu().numpy();out[:,4]=np.where(out[:,4]>=0,1.,-1.);return out
 def verify(self):
  assert fingerprint(self.base.vision,self.base.generator,self.base.encoder)==self.base_reference
  if self.skill:self.skill.assert_frozen()
