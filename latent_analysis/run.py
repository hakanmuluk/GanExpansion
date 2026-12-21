"""Run immutable per-scene batches in parallel; store raw padded trajectories atomically."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
from multiprocessing.util import Finalize
from pathlib import Path
import time

import numpy as np

from .plan import sha

RUNNER = None
OUTPUT = None
PLAN_SHA = None


def initialize(domain,repo,inputs,device,output,plan_sha):
    global RUNNER,OUTPUT,PLAN_SHA
    import torch
    from .rollout import CubeRunner,RoomRunner
    torch.set_num_threads(1)
    RUNNER = CubeRunner(repo,inputs,device) if domain=='cube' else RoomRunner(repo,device)
    OUTPUT,PLAN_SHA=output,plan_sha
    Finalize(None,RUNNER.close,exitpriority=10)


def stem(batch):
    return f"{batch['task']}_{batch['index']:03d}"


def files(output,batch):
    folder=output/batch['domain']
    name=stem(batch)
    return folder/f'{name}.json',folder/f'{name}.npz'


def complete(output,batch,plan_sha):
    record,array=files(output,batch)
    if not record.exists() or not array.exists():return False
    value=json.loads(record.read_text())
    assert value['plan_sha256']==plan_sha and value['reset_seed']==batch['reset_seed']
    assert value['array_sha256']==sha(array)
    assert [r['id'] for r in value['rows']]==[j['id'] for j in batch['jobs']]
    return True


def padded(arrays):
    fields={}
    for field in arrays[0]:
        values=[a[field] for a in arrays]
        length=max(len(v) for v in values)
        result=np.full((len(values),length,*values[0].shape[1:]),np.nan,np.float32)
        for i,v in enumerate(values):result[i,:len(v)]=v
        fields[field]=result
    return fields


def execute(batch):
    record,array=files(OUTPUT,batch)
    if complete(OUTPUT,batch,PLAN_SHA):return str(record),len(batch['jobs']),0.
    record.parent.mkdir(parents=True,exist_ok=True)
    rows,arrays=[],[]
    start=time.monotonic()
    for job in batch['jobs']:
        row,trace=RUNNER.run(batch,job)
        rows.append(row);arrays.append(trace)
    temporary=array.with_suffix('.writing.npz')
    np.savez_compressed(temporary,**padded(arrays))
    temporary.replace(array)
    value={k:v for k,v in batch.items() if k!='jobs'}
    value.update(plan_sha256=PLAN_SHA,array_sha256=sha(array),rows=rows,wall_seconds=time.monotonic()-start)
    staged=record.with_suffix('.writing')
    staged.write_text(json.dumps(value,separators=(',',':'))+'\n')
    staged.replace(record)
    return str(record),len(rows),value['wall_seconds']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('cube','tworoom'),required=True)
    p.add_argument('--task',choices=('waypoint','keepout'),help='Optional task filter for a preflight')
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--device',default='cuda')
    p.add_argument('--stage',choices=('initial','interpolation'),default='initial')
    p.add_argument('--limit-batches',type=int)
    a=p.parse_args()
    plan_sha=sha(a.plan)
    plan=json.loads(a.plan.read_text())
    batches=[b for b in plan[f'{a.stage}_batches'] if b['domain']==a.domain and
             (a.task is None or b['task']==a.task)]
    if a.limit_batches is not None:batches=batches[:a.limit_batches]
    # For matched interpolation records, protect the original stage using a
    # separate output directory and a different frozen plan digest.
    pending=[b for b in batches if not complete(a.out,b,plan_sha)]
    print(f'{a.domain} {a.stage}: {len(pending)}/{len(batches)} batches remain',
          sum(len(b['jobs']) for b in pending),'episodes',flush=True)
    init=(a.domain,a.repo,a.inputs,a.device,a.out,plan_sha)
    if pending:
        with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=init) as pool:
            futures={pool.submit(execute,b):b for b in pending}
            for done in as_completed(futures):
                name,n,seconds=done.result()
                print('COMPLETE',name,n,round(seconds,2),flush=True)
    assert all(complete(a.out,b,plan_sha) for b in batches)
    print('ALL COMPLETE',a.domain,a.stage,len(batches),sum(len(b['jobs']) for b in batches),flush=True)


if __name__=='__main__':
    main()
