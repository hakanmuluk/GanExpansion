import numpy as np
import torch
from cube.cube_gan.style import decode_style
from cube.cube_gan.expert import Style
from .env import reset_case, snapshot, goal_position
from .geometry import axis_frame

def case(env,seed):
    ob,info=reset_case(env,seed);initial=info["privileged/block_0_pos"].copy();goal=goal_position(env)
    state=snapshot(env);rng=np.random.default_rng(seed+53);z=rng.standard_normal(2).astype(np.float32)
    mode,amp,speed=decode_style(torch.tensor(z));style=Style(int(mode),float(amp),float(speed))
    return {"seed":seed,"initial_state":state,"initial_cube":initial,"goal":goal,"base_z":z},style


def constraint(case,style,skill,seed):
    start,goal=case["initial_cube"],case["goal"];_,_,_,perp,_=axis_frame(start,goal,start)
    side=-1 if style.mode==0 else 1;rng=np.random.default_rng(seed+79)
    xy=(start[:2]+goal[:2])/2+side*style.amplitude*perp
    if skill=="waypoint":xy+=side*rng.uniform(.050,.065)*perp
    return np.r_[xy,.20,rng.uniform(.020,.025)]
