"""Measure published base and standalone adapter deployed parameter/storage counts."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from baselines.domain_expansion.model import sha256
from visual_latent16.models import load_base,load_skill
from visual_latent16.waypoint_ablation import parameter_breakdown
from .model import counts


def size_of_state(state, folder, label):
    p=Path(folder)/f'{label}.pt'
    torch.save(state,p)
    return p.stat().st_size


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cube-models',type=Path,required=True)
    parser.add_argument('--cube-waypoint',type=Path,required=True)
    parser.add_argument('--tworoom-models',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result={}
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        for domain,root,tasks in [('cube',args.cube_models,('waypoint','keepout','tshape','pushbox')),
                                  ('tworoom',args.tworoom_models,('keepout','waypoint'))]:
            path=root/'base.pt'
            base,_=load_base(path,'cpu')
            deployed={k:v for k,v in base.state_dict().items() if k.startswith(('vision.','generator.'))}
            row=dict(base=counts(base),base_sha256=sha256(path),
                     base_checkpoint_bytes=path.stat().st_size,
                     base_inference_tensor_bytes=size_of_state(deployed,temp,domain+'_base'),
                     skills={})
            for task in tasks:
                checkpoint=args.cube_waypoint if domain=='cube' and task=='waypoint' else root/f'{task}.pt'
                skill,_=load_skill(checkpoint,base,'cpu')
                breakdown=parameter_breakdown(skill)
                state={name:tensor for name,tensor in skill.state_dict().items()
                       if name.startswith(('vision.','actor.mapping.','actor.context.','actor.input_lora.',
                           'actor.layer_lora.','actor.output_lora.','actor.modulations.','actor.output_modulation.'))}
                # Every added inference parameter is represented in the slim storage payload.
                assert sum(t.numel() for t in state.values())==breakdown['additional_inference']
                row['skills'][task]=dict(**breakdown,original_checkpoint_bytes=checkpoint.stat().st_size,
                    additional_inference_tensor_bytes=size_of_state(state,temp,domain+'_'+task),
                    checkpoint_sha256=sha256(checkpoint))
            result[domain]=row
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print('Measured both Base policies and all six released adapters',flush=True)


if __name__=='__main__':
    main()
