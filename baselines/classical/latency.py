"""Measure single-observation inference latency without simulator timing."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from visual_latent16.models import load_base
from baselines.domain_expansion.model import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--trials',type=int,default=100)
    a=p.parse_args()
    model,saved=load_base(a.checkpoint,a.device)
    model.eval().requires_grad_(False)
    generator=torch.Generator(device='cpu').manual_seed(43)
    image=torch.randint(0,256,(1,1,2,3,256,256),generator=generator,dtype=torch.uint8).to(a.device)
    z=torch.randn((1,16),generator=generator).to(a.device)
    hidden=None
    def sync():
        if a.device.startswith('cuda'):torch.cuda.synchronize()
    timings=[]
    with torch.inference_mode():
        for i in range(a.trials+10):
            sync();start=time.perf_counter()
            output,hidden=model(image,z,hidden)
            sync();elapsed=time.perf_counter()-start
            if i>=10:timings.append(elapsed*1000)
    assert output.shape==(1,1,16,5) and output.isfinite().all()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(checkpoint_sha256=sha256(a.checkpoint),gpu=torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'CPU',
        trials=a.trials,image_shape=list(image.shape),mean_ms=float(np.mean(timings)),p50_ms=float(np.median(timings)),
        p95_ms=float(np.quantile(timings,.95)),torch_version=str(torch.__version__)),indent=2)+'\n')


if __name__=='__main__':
    main()
