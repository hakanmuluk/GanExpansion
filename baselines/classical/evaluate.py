"""Evaluate a selected classical checkpoint on Base and the learned skill."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from baselines.domain_expansion.model import sha256
from baselines.domain_expansion.train import write_json
from rgb_cube.benchmark import PROTOCOL
from tworoom_rgb.benchmark import trial, summary
from tworoom_rgb.environment import Scene, make_env

from .inputs import configuration
from .policy import TwoRoomAgent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('cube','tworoom'),required=True)
    p.add_argument('--task',required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--protocol',type=Path,default=Path('cases/tworoom-256-confirmation.json'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--limit',type=int,default=256)
    args=p.parse_args()
    assert 1<=args.limit<=256
    cfg=configuration(args.domain,args.task)
    checkpoint=args.checkpoint.resolve()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['info']['domain']==args.domain and saved['info']['skill']==args.task
    assert saved['step']==cfg['steps'] or (args.limit<256 and saved['info']['smoke'])
    del saved
    digest=sha256(checkpoint)
    args.out.mkdir(parents=True,exist_ok=True)
    protocol=PROTOCOL if args.domain=='cube' else args.protocol
    assert sha256(protocol)==cfg['protocol_sha256']
    for task in ('base',args.task):
        start=time.monotonic()
        out=args.out/task
        if args.domain=='cube':
            if (out/'summary.json').exists():
                assert (out/'records.json').exists()
            else:
                if out.exists(): out.rename(args.out/f'{task}_interrupted_{time.time_ns()}')
                subprocess.run([sys.executable,'-m','rgb_cube.benchmark','evaluate','--task',task,
                    '--base',str(checkpoint),'--checkpoint',str(checkpoint),
                    '--policy','baselines.classical.policy:build','--out',str(out),'--device',args.device,
                    '--workers',str(args.workers),'--limit',str(args.limit)],check=True)
            records=json.loads((out/'records.json').read_text())
            report=json.loads((out/'summary.json').read_text())
            assert report['checkpoint']==str(checkpoint) and report['trials']==args.limit
        else:
            torch.set_num_threads(1)
            panel=json.loads(protocol.read_text())['splits']['heldout'][task]
            assert len(panel['cases'])==256
            agent=TwoRoomAgent(checkpoint,task,args.device)
            env=make_env()
            records=[]
            try:
                for index,case in enumerate(panel['cases'][:args.limit]):
                    seed=np.random.SeedSequence([panel['latent_seed'],index,0,1616])
                    draws=np.random.default_rng(seed).standard_normal((2,16)).astype(np.float32)
                    result=trial(env,agent,Scene.from_manifest(case),task,seed,'fill')
                    records.append(dict(reset_seed=case['reset_seed'],cross_room=case['cross_room'],
                        base_z=draws[0].tolist(),private_z=draws[1].tolist(),**result))
                agent.verify()
            finally:
                env.close()
            report=dict(task=task,all=summary(records),
                        same_room=summary(r for r in records if not r['cross_room']),
                        cross_room=summary(r for r in records if r['cross_room']),
                        results=records)
            out.mkdir(exist_ok=True)
            write_json(out/'records.json',records)
            write_json(out/'summary.json',report)
        score=sum(bool(row['success']) for row in records)
        assert len(records)==args.limit and sha256(checkpoint)==digest
        write_json(out/'CLASSICAL_EVAL.json',dict(complete=True,checkpoint_sha256=digest,
            checkpoint=str(checkpoint),task=task,trials=len(records),successes=score,
            protocol_sha256=cfg['protocol_sha256'],seconds=time.monotonic()-start,
            device=args.device,gpu=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else 'CPU',
            renderer='native EGL' if args.domain=='cube' else 'native SDL',
            torch_version=str(torch.__version__),cuda_version=torch.version.cuda))
        print(task,score,'/',len(records),flush=True)
    write_json(args.out/'DONE.json',dict(complete=True,checkpoint_sha256=digest,trials=args.limit))


if __name__=='__main__':
    main()
