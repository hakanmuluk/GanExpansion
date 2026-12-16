"""External physics audit; never imported or called by a neural policy."""
import numpy as np
class TransportAudit:
 def __init__(self,env,info):
  self.task=env.object_task;self.initial=np.asarray(info['privileged/block_0_pos']).copy();self.goal=env._data.mocap_pos[env._cube_target_mocap_ids[0]].copy();self.previous=self.initial.copy();self.previous_lifted_stem=False;self.lifted_stem_steps=0;self.held_xy_transport=0.;self.held_goal_progress=0.;self.distance=float(np.linalg.norm(self.goal[:2]-self.initial[:2]))
 def update(self,info,metrics):
  p=np.asarray(info['privileged/block_0_pos']);held=bool(metrics['stem_bilateral']and p[2]>.08)
  if held:
   self.lifted_stem_steps+=1
   d=self.goal[:2]-self.initial[:2];self.held_goal_progress=max(self.held_goal_progress,float(np.dot(p[:2]-self.initial[:2],d)/max(float(d@d),1e-10)))
  if held and self.previous_lifted_stem:self.held_xy_transport+=float(np.linalg.norm(p[:2]-self.previous[:2]))
  self.previous=p.copy();self.previous_lifted_stem=held
 def satisfied(self):
  return self.task!='tshape' or(self.lifted_stem_steps>=3 and self.held_xy_transport>=.60*self.distance and self.held_goal_progress>=.80)
 def report(self):
  return dict(lifted_stem_steps=self.lifted_stem_steps,held_xy_transport_m=self.held_xy_transport,initial_goal_xy_distance_m=self.distance,held_goal_progress=self.held_goal_progress,minimum_held_transport_fraction=.60,minimum_held_goal_progress=.80,minimum_lifted_stem_steps=3,lifted_threshold_m=.08,transport_satisfied=bool(self.satisfied()))
