"""Run one matched ablation with a real-data smoke gate, resumable training and frozen evaluation."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

from baselines.domain_expansion.model import sha256
from baselines.domain_expansion.verify import verify_hash
from rgb_cube.benchmark import PROTOCOL
from .verify_inputs import PLAN


def configuration(variant):
    if variant.startswith('rank_'):
        rank = int(variant.split('_')[1])
        if rank not in (0,1,4,8,16,32,64):
            raise ValueError('Unsupported rank')
        return 'rank', rank
    if variant in ('input_conditioning','deterministic'):
        return variant,32
    raise ValueError('Unknown variant')


def write(path, value):
    staging = path.with_suffix('.partial')
    staging.write_text(json.dumps(value,indent=2)+'\n')
    staging.replace(path)


def launch(module,options,log):
    print(module,' '.join(map(str,options)),flush=True)
    with log.open('a',buffering=1) as journal:
        subprocess.run([sys.executable,'-m',module,*map(str,options)],stdout=journal,
                       stderr=subprocess.STDOUT,check=True)


def train(args, mode, rank, folder, steps):
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/f'step_{steps:06d}.pt'
    done=folder/'DONE.json'
    completed = (done.exists() and final.exists()
                 and json.loads(done.read_text()).get('complete')
                 and json.loads(done.read_text()).get('step')==steps)
    command=['--task','waypoint','--data',args.target/'teacher','--base',args.base,
             '--run',folder,'--steps',steps,'--save-every',min(500,steps),
             '--seed',args.seed,'--batch',8,'--replace-base-latent','--adapter-rank',rank,
             '--shared-skill-recipe','--cache-frozen-visual','--waypoint-ablation',mode,
             '--device',args.device]
    if not completed:
        if (folder/'latest.pt').is_file():
            command.extend(('--resume',folder/'latest.pt'))
        launch('visual_cube16.train_posterior_sample',command,folder.parent/(folder.name+'.log'))
    assert final.exists() and json.loads(done.read_text())['step']==steps
    audits=[json.loads(line) for line in (folder/'gradient_audit.jsonl').read_text().splitlines()]
    for audit in audits:
        assert all(value is not None and math.isfinite(value) for value in audit['gradients'].values())
    # The zero-initialized pathways can have zero gradients at the first
    # update. Check that each intended tensor was reached on audited updates.
    names={key for audit in audits for key in audit['gradients']}
    disconnected=[key for key in names if not any(audit['gradients'].get(key,0)>0 for audit in audits)]
    if disconnected:
        raise RuntimeError(f'No nonzero gradient observed in intended parameter tensors: {disconnected}')
    return final


def verify_model(args, mode, rank, checkpoint, step, result):
    launch('waypoint_ablations.verify_checkpoint',['--base',args.base,'--checkpoint',checkpoint,
           '--data',args.target/'teacher','--mode',mode,'--rank',rank,'--expected-step',step,
           '--device',args.device,'--out',result],result.with_suffix('.log'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',required=True,choices=('rank_0','rank_1','rank_4','rank_8','rank_16',
                        'rank_32','rank_64','input_conditioning','deterministic'))
    parser.add_argument('--seed',type=int,default=44)
    for name in ('base','reference','target','receipt','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--reuse-reference',action='store_true')
    parser.add_argument('--historical-reference',type=Path,help='Original rank-32 config, loss log and resource record')
    parser.add_argument('--smoke-only',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(PLAN.read_text())
    mode,rank=configuration(args.variant)
    if args.reuse_reference and (args.variant!='rank_32' or args.seed!=44 or not args.historical_reference):
        parser.error('Reuse the released rank-32 checkpoint only as the matched seed-44 reference')
    if args.seed not in [cfg['seed'],*cfg['extra_seeds']]:
        parser.error('Use a matched study seed')
    verify_hash(args.base,cfg['base_sha256'])
    verify_hash(args.reference,cfg['released_skill_sha256'])
    verify_hash(PROTOCOL,cfg['protocol_sha256'])
    receipt=json.loads(args.receipt.read_text())
    assert receipt['complete'] and receipt['config']==cfg
    assert receipt['target']['exact_original_hdf5'] and receipt['target']['demonstrations']==1021
    assert Path(receipt['target']['root'])==(args.target/'teacher').resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    meta=dict(variant=args.variant,mode=mode,rank=rank,seed=args.seed,selected_updates=3000,
              batch=8,base_sha256=cfg['base_sha256'],protocol_sha256=cfg['protocol_sha256'],
              input_receipt_sha256=sha256(args.receipt),reused_released_reference=args.reuse_reference)
    write(args.out/'experiment.json',meta)
    if args.reuse_reference:
        primary=args.out/'primary'
        primary.mkdir(exist_ok=True)
        checkpoint=primary/'step_003000.pt'
        if not checkpoint.exists():
            shutil.copy2(args.reference,checkpoint)
        for name in ('config.json','train.jsonl','DONE.json'):
            if not (primary/name).exists():
                shutil.copy2(args.historical_reference/name,primary/name)
        verify_hash(checkpoint,cfg['released_skill_sha256'])
    else:
        smoke=train(args,mode,rank,args.out/'smoke',8)
        if not (args.out/'smoke_verified.json').exists():
            verify_model(args,mode,rank,smoke,8,args.out/'smoke_verified.json')
        if args.smoke_only:
            return
        checkpoint=train(args,mode,rank,args.out/'primary',3000)
    if not (args.out/'checkpoint_verified.json').exists():
        verify_model(args,mode,rank,checkpoint,3000,args.out/'checkpoint_verified.json')
    evaluation=args.out/'eval'
    if not (evaluation/'summary.json').exists():
        if evaluation.exists():
            # An interrupted benchmark has no reusable completed records.
            evaluation.rename(args.out/f'eval_interrupted_{time.time_ns()}')
        launch('rgb_cube.benchmark',['evaluate','--task','waypoint','--base',args.base,'--checkpoint',checkpoint,
               '--out',evaluation,'--device',args.device,'--workers',args.workers],args.out/'eval.log')
    summary=json.loads((evaluation/'summary.json').read_text())
    assert summary['trials']==256 and summary['full_frozen_split']
    if args.seed==44 and args.variant in cfg['qualitative_variants'] and not (args.out/'trajectories.json').exists():
        launch('waypoint_ablations.trajectories',['--base',args.base,'--checkpoint',checkpoint,
               '--out',args.out/'trajectories.json','--device',args.device],args.out/'trajectories.log')
    write(args.out/'DONE.json',dict(complete=True,variant=args.variant,seed=args.seed,
        final_checkpoint_sha256=sha256(checkpoint),successes=summary['successes'],trials=summary['trials']))
    print('Completed matched experiment',args.variant,args.seed,summary['successes'],'/ 256',flush=True)


if __name__=='__main__':
    main()
