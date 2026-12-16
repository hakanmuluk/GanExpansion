"""Recorded task-specific objectives, with RGB replacing numeric observations."""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class Recipe:
    rec:float=10.;known:float=10.;label:float=2.;latent:float=1.;kl:float=.005;adv:float=.03;keep:float=.1
    feedback:float=5.;prefix:float=0.;counterfactual:float=0.
    cycle_every:int=1;cycle_batch:int=8;cycle_execute:int=8
    posterior_warmup:int=1000;posterior_noise_ramp:bool=True
    adversarial_ramp:int=500;legacy_gripper:bool=False;binary_cycle_gripper:bool=False
    action_r1:bool=True;separate_clip:bool=False;raw_skill_inference:bool=False
    transport_weight:float=1.
    def dictionary(self):return asdict(self)

def recipe_for(task,name):
    if name=='preliminary':return Recipe()
    if name!='published':raise ValueError(name)
    if task=='base':return Recipe(kl=.01,adv=.05,keep=0.,cycle_execute=1,adversarial_ramp=300,legacy_gripper=True)
    if task=='keepout':return Recipe(rec=5.,known=40.,latent=.25,adv=.02,keep=.05,feedback=10.,prefix=40.,counterfactual=20.,cycle_every=4,cycle_batch=4,cycle_execute=1,posterior_warmup=500,posterior_noise_ramp=False,adversarial_ramp=300,binary_cycle_gripper=True,action_r1=False,separate_clip=True,raw_skill_inference=True,transport_weight=3.)
    if task=='waypoint':return Recipe(known=20.,latent=.5,feedback=5.,prefix=40.,cycle_every=4,cycle_batch=4,cycle_execute=8,posterior_warmup=500,posterior_noise_ramp=False,adversarial_ramp=300,legacy_gripper=True,action_r1=False,raw_skill_inference=True)
    raise ValueError(task)
