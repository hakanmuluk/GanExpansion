"""Record matched qualitative Waypoint cube paths without exposing simulator state to the policy."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rgb_cube.benchmark import cases
from cube_addons import env as native_env
from cube_addons.probe import case, constraint
from cube.cube_gan.env import close_env
from visual_cube.render import Cameras
from visual_cube.evaluate import episode
from visual_latent16.policy import Agent
from .verify_inputs import PLAN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','checkpoint','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(1)
    plan=json.loads(PLAN.read_text())
    panel=cases()['cases']['waypoint']
    env=native_env.make_env(256)
    camera=Cameras(env,256,single_sample=True)
    rows=[]
    try:
        for index in plan['qualitative_case_indices']:
            seed=panel['reset_seeds'][index]
            rng=np.random.default_rng(np.random.SeedSequence([panel['latent_seed'],index,0,1616]))
            base_z,private_z=rng.standard_normal((2,16)).astype(np.float32)
            scene,style=case(env,seed)
            start,goal=scene['initial_cube'],scene['goal']
            spec=constraint(scene,style,'waypoint',seed)
            agent=Agent(args.base,case='waypoint',waypoint=args.checkpoint,base_z=base_z,
                        private_z=private_z,device=args.device)
            path=[start.tolist()]
            original=native_env.step_traced
            def traced(*values,**options):
                result, trace=original(*values,**options)
                path.extend(np.asarray(trace)[1:].tolist())
                return result,trace
            with patch.object(native_env,'step_traced',traced):
                score=episode(env,camera,agent,start,goal,spec=spec,skill='waypoint')
            rows.append(dict(case_index=index,reset_seed=seed,base_z=base_z.tolist(),skill_z=private_z.tolist(),
                             start=start.tolist(),goal=goal.tolist(),waypoint=spec.tolist(),score=score,path=path))
    finally:
        camera.close()
        close_env(env)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+'\n')
    print('Recorded',len(rows),'prespecified matched qualitative trajectories.')


if __name__=='__main__':
    main()
