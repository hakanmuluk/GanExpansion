"""Select explicitly labeled successful interpolation examples and freeze codes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import crossing_events
from .metrics import load_batches, distance
from .plan import sha,row


def spherical(a,b,alpha):
    if alpha in (0.,1.): return a if alpha==0 else b
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    u,v=a/na,b/nb
    angle=np.arccos(np.clip(np.dot(u,v),-1,1))
    if abs(np.sin(angle))<1e-6:return (1-alpha)*a+alpha*b
    return ((1-alpha)*na+alpha*nb)*(np.sin((1-alpha)*angle)*u+np.sin(alpha*angle)*v)/np.sin(angle)


def route(path):
    return tuple(e['door'] for e in crossing_events(path))


def candidate(batch,rows,traces):
    path='cube' if batch['domain']=='cube' else 'positions'
    good=[i for i,r in enumerate(rows) if r['family']=='within' and r['success']]
    best=None
    routes={i:route(traces[i][path]) for i in good} if path=='positions' else {}
    for j,i in enumerate(good):
        for k in good[j+1:]:
            a,b=traces[i][path],traces[k][path]
            distinct=bool(routes and len(routes[i])==len(routes[k])==1 and routes[i]!=routes[k])
            d=distance(a,b)
            score=(distinct,d)
            if best is None or score>best[0]:best=(score,i,k)
    if best is None:return None
    score,i,j=best
    return dict(batch=batch,rows=[rows[i],rows[j]],routes=[list(routes[i]),list(routes[j])] if routes else [],
                different_single_doors=score[0],distance=score[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--domain',choices=('cube','tworoom'),required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plan_path=a.archive/'plan.json';plan=json.loads(plan_path.read_text())
    geo=json.loads((a.archive/'inputs/geometry_feasibility.json').read_text())['tasks']
    candidates=[]
    for batch,rows,traces in load_batches(plan_path,a.archive/'runs/initial',a.domain):
        c=candidate(batch,rows,traces)
        if c:candidates.append(c)
    examples=[];batches={}
    for task in ('waypoint',) if a.domain=='cube' else ('waypoint','keepout'):
        eligible=[c for c in candidates if c['batch']['task']==task]
        predefined=plan['cube_predefined_examples'] if a.domain=='cube' else plan['tworoom_predefined_examples'][task][::-1]
        pre=next((c for index in predefined for c in eligible if c['batch']['index']==index),None)
        def score(c):
            both=a.domain=='tworoom' and geo[task][c['batch']['index']]['both_feasible']
            return (bool(both and c['different_single_doors']),c['different_single_doors'],c['distance'])
        remaining=[c for c in eligible if pre is None or c['batch']['index']!=pre['batch']['index']]
        chosen=[('predefined',pre),('outcome_selected',max(remaining,key=score) if remaining else None)]
        for label,c in chosen:
            if c is None:continue
            b=c['batch'];r1,r2=c['rows'];z1,z2=np.array(r1['skill_z'],np.float32),np.array(r2['skill_z'],np.float32)
            base=np.array(r1['base_z'],np.float32);assert r1['base_z']==r2['base_z']
            name=f'{task}_{label}_{b["index"]:03d}'
            examples.append(dict(example=name,task=task,index=b['index'],label=label,endpoint_ids=[r1['id'],r2['id']],
                                 endpoint_routes=c['routes'],endpoint_path_rms=c['distance'],different_single_doors=c['different_single_doors']))
            new=batches.setdefault((task,b['index']),{**b,'jobs':[]})
            for method in ('linear','spherical'):
                for step in range(11):
                    alpha=step/10
                    z=(1-alpha)*z1+alpha*z2 if method=='linear' else spherical(z1,z2,alpha)
                    new['jobs'].append(row(f'{name}_{method}_{step:02d}','interpolation',method,base,z.astype(np.float32),
                                           example=name,alpha=alpha,endpoint_ids=[r1['id'],r2['id']]))
    result=dict(initial_plan_sha256=sha(plan_path),domain=a.domain,examples=examples,interpolation_batches=list(batches.values()))
    raw=json.dumps(result,indent=2)+'\n'
    if a.out.exists():assert a.out.read_text()==raw
    else:a.out.write_text(raw)
    print(json.dumps(examples,indent=2));print('Frozen',sum(len(b['jobs']) for b in batches.values()),'rollouts',sha(a.out))

if __name__=='__main__':main()
