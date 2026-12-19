"""Check matched final policy, optimizer state, and inference round trip."""
import argparse
import json
from pathlib import Path

import torch

from baselines.domain_expansion.model import sha256
from baselines.domain_expansion.train import write_json
from visual_latent16.models import load_base, fingerprint
from .model import counts
from .inputs import configuration


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--step',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run=args.run
    selected=run/f'step_{args.step:06d}.pt'
    policy,saved=load_base(selected,'cpu')
    done=json.loads((run/'DONE.json').read_text())
    assert done['complete'] and done['step']==args.step
    assert all(done['all_components_changed'].values())
    assert done['final_checkpoint_sha256']==sha256(selected)
    ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    assert ck['step']==args.step
    info=saved['info']
    cfg=configuration(info['domain'],info['skill'])
    assert info['batch']==cfg['batch'] and info['seed']==cfg['seed']
    assert info['steps']==args.step and info['parameter_counts']==counts(policy)
    assert 'source_replay' in info and info['source_replay'] is False
    assert ck['info']==info
    for name in ('optimizer','optimizer_d','batches','torch_rng','cuda_rng','python_rng','ema_model','raw_model'):
        assert name in ck
    assert ck['optimizer']['state'] and ck['optimizer_d']['state']
    assert all(torch.equal(t,ck['ema_model'][k]) for k,t in saved['model'].items())
    assert all(torch.equal(t,ck['model'][k]) for k,t in saved['model'].items())
    assert fingerprint(policy.vision,policy.generator)!=info['initial_deploy_fingerprint']
    deployment=torch.load(run/'deployment.pt',map_location='cpu',weights_only=True)
    assert set(deployment['model'])=={k for k in saved['model'] if k.startswith(('vision.','generator.'))}
    assert all(torch.equal(t,saved['model'][k]) for k,t in deployment['model'].items())
    policy.eval()
    torch.set_num_threads(2)
    torch.manual_seed(44)
    image=torch.randint(0,256,(1,1,2,3,32,32),dtype=torch.uint8)
    z=torch.randn(1,16)
    with torch.no_grad():
        a,_=policy(image,z)
    policy.load_state_dict(ck['ema_model'])
    with torch.no_grad():
        b,_=policy(image,z)
    assert torch.equal(a,b) and a.shape==(1,1,16,5) and a.isfinite().all()
    write_json(args.out,dict(verified=True,step=args.step,checkpoint_sha256=sha256(selected),
        optimizer_sha256=sha256(run/'latest.pt'),deployment_sha256=sha256(run/'deployment.pt'),
        model_fingerprint=fingerprint(policy),counts=counts(policy),mode=info['mode'],skill=info['skill'],
        inference_roundtrip_bitwise=True,optimizer_and_rng_saved=True,all_components_changed=True))
    print('Verified checkpoint, exact EMA prediction round trip and full optimizer/RNG state',flush=True)


if __name__=='__main__':
    main()
