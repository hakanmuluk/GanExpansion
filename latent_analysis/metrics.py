"""Scene-matched trace loading, alignment and uncertainty estimates."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from .plan import sha
from .run import complete, files


def load_batches(plan_path, output, domain, stage='initial'):
    plan = json.loads(plan_path.read_text())
    digest = sha(plan_path)
    for batch in plan[f'{stage}_batches']:
        if batch['domain'] != domain:
            continue
        assert complete(output,batch,digest), f'Incomplete {batch["task"]}/{batch["index"]}'
        record, path = files(output,batch)
        data = json.loads(record.read_text())
        with np.load(path,allow_pickle=False) as arrays:
            traces = []
            for i,(row,job) in enumerate(zip(data['rows'],batch['jobs'])):
                assert all(row[key] == value for key,value in job.items())
                trace = {}
                for field in arrays.files:
                    length = (row['steps']+7)//8 if field=='chunks' else row['steps']+1
                    values = arrays[field][i]
                    assert len(values)>=length and np.isfinite(values[:length]).all()
                    assert np.isnan(values[length:]).all()
                    trace[field] = values[:length].copy()
                traces.append(trace)
        for field in ('initial_rgb_sha256','initial_marked_sha256','initial_state_sha256'):
            fingerprints = {r[field] for r in data['rows'] if field in r}
            assert len(fingerprints)<=1, f'Unmatched initial fingerprints {record}: {field}'
        yield batch, data['rows'], traces


def resample(values, samples=101, arc=True):
    """Align by normalized path arc length, or normalized replanning time."""
    values=np.asarray(values,dtype=float)
    shape=values.shape[1:]
    flat=values.reshape(len(values),-1)
    if len(flat)==1:
        return np.repeat(values,samples,axis=0)
    if arc:
        t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(flat,axis=0),axis=1))]
        if t[-1]<1e-12:
            return np.repeat(values[:1],samples,axis=0)
        t,index=np.unique(t/t[-1],return_index=True)
        flat=flat[index]
    else:
        t=np.linspace(0,1,len(flat))
    grid=np.linspace(0,1,samples)
    return np.stack([np.interp(grid,t,col) for col in flat.T],axis=-1).reshape(samples,*shape)


def pairwise(values, action=False, aligned=False):
    if len(values)<2:
        return np.array([],float)
    if not aligned:
        values=[resample(v,samples=30 if action else 101,arc=not action) for v in values]
    values=np.asarray(values,dtype=float)
    # RMS Euclidean position; RMS per action component for action chunks.
    denominator=np.prod(values.shape[1:]) if action else values.shape[1]
    return pdist(values.reshape(len(values),-1))/np.sqrt(denominator)


def distance(a,b,action=False):
    return float(pairwise([a,b],action=action)[0])


def approach(path,center,window=.06):
    """Last six cm of traveled path before closest control-step approach."""
    end=int(np.argmin(np.linalg.norm(path-center,axis=1)))
    partial=path[:end+1]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(partial,axis=0),axis=1))]
    target=max(0,arc[-1]-window)
    i=int(np.searchsorted(arc,target))
    if i==0 or i==len(arc) or arc[i]==target:
        return partial[min(i,len(partial)-1):]
    frac=(target-arc[i-1])/(arc[i]-arc[i-1])
    return np.vstack([partial[i-1]+frac*(partial[i]-partial[i-1]),partial[i:]])


def wilson(k,n):
    if not n:return [None,None]
    p=k/n;z=1.95996398454;d=1+z*z/n
    center=(p+z*z/(2*n))/d
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,center-radius)),float(min(1,center+radius))]


def bootstrap(values):
    a=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    if not len(a): return dict(n=0,mean=None,ci95=[None,None])
    rng=np.random.default_rng(20261221)
    means=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
    return dict(n=len(a),mean=float(a.mean()),ci95=np.quantile(means,[.025,.975]).tolist())
