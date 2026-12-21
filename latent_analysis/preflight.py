"""Verify released checkpoint bytes, learned latent paths and recorded runtime."""
import argparse
import json
from pathlib import Path
import platform

from .plan import sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    import torch,mujoco,numpy
    torch.set_num_threads(1)
    assets={}
    for catalog in ('rgb_cube/assets.json','tworoom_rgb/assets.json'):
        entries=json.loads((a.repo/catalog).read_text())['assets']
        for entry in entries:
            if catalog.startswith('rgb_cube'):
                if entry['name'] not in ('base.pt','waypoint.pt'):continue
                path=a.repo/'models'/entry['name']
            else:
                if entry['name'] not in ('base.pt','waypoint.pt','keepout.pt','tworoom-256-confirmation.json'):continue
                path=a.repo/entry['path']
            assert sha(path)==entry['sha256'] and path.stat().st_size==entry['bytes']
            assets[str(path.relative_to(a.repo))]=entry['sha256']
    checkpoints=json.loads((a.inputs/'deterministic_checkpoints.json').read_text())
    for name,entry in checkpoints.items():
        path=a.inputs/name
        assert sha(path)==entry['sha256'] and path.stat().st_size==entry['bytes']
        assets[f'inputs/{name}']=entry['sha256']
    models={}
    from visual_latent16.models import load_base,load_skill
    for domain,task in (('cube','waypoint'),('tworoom','waypoint'),('tworoom','keepout')):
        folder=a.repo/'models' if domain=='cube' else a.repo/'models/tworoom'
        base,saved=load_base(folder/'base.pt','cpu')
        assert base.config.z_dim==16 and base.config.horizon==16 and base.config.action_dim==5
        for variant,pth in [('full',folder/f'{task}.pt')]+([(f'deterministic_{seed}',a.inputs/f'deterministic-seed{seed}.pt') for seed in (44,45,46)] if domain=='cube' else []):
            skill,info=load_skill(pth,base,'cpu')
            config=skill.actor.config
            assert config.new_z_dim==16 and config.replace_base_latent
            assert not config.sign_feature and not config.no_new_latent and not config.transport_gate
            assert config.rank==(32 if domain=='cube' else 64)
            if variant.startswith('deterministic'):
                assert skill.actor.mode=='deterministic' and skill.actor.mapping is None
            models[f'{domain}/{task}/{variant}']=dict(step=info['step'],
                adapter_config=dict(vars(config)),marker_delta=info['info'].get('rgb_skill_marker_delta',False),
                visual_precision=info['info']['visual_precision'],
                mode=info['info'].get('waypoint_ablation_mode'),has_private_mapping=skill.actor.mapping is not None,
                image_size=info['info']['image_size'],model_config=info['info']['model_config'])
    result=dict(verified=True,models=models,assets=assets,torch=str(torch.__version__),cuda=torch.version.cuda,
                numpy=numpy.__version__,mujoco=mujoco.__version__,python=platform.python_version(),
                gpu=torch.cuda.get_device_name(0))
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('Verified all',len(models),'learned policy architectures and exact release/ablation checkpoints')

if __name__=='__main__':
    main()
