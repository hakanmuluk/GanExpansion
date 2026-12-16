import numpy as np
from cube_addons.geometry import axis_frame

def independent_spec(case,style,skill,seed):
    rng=np.random.default_rng(seed+(171 if skill=='keepout' else 293))
    initial,goal=case['initial_cube'],case['goal']
    _,_,axis,perp,_=axis_frame(initial,goal,initial)
    p=rng.uniform(.42,.58);sign=-1. if style.mode==0 else 1.
    xy=initial[:2]+(goal[:2]-initial[:2])*p+sign*style.amplitude*np.sin(np.pi*p)*perp
    if skill=='keepout':
        xy+=rng.uniform(-.012,.012)*perp;height=rng.uniform(.185,.215);radius=rng.uniform(.014,.030)
    else:
        xy+=float(rng.choice([-1.,1.]))*rng.uniform(.035,.075)*perp
        height=rng.uniform(.18,.22);radius=rng.uniform(.024,.038)
    return np.r_[xy,height,radius]
