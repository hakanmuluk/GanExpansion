"""Evaluate the single-checkpoint expansion or released reference on a frozen Cube task."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from rgb_cube.benchmark import PROTOCOL
from .model import sha256
from .train import read,write_json
from .verify import require


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--role',choices=('expanded-base','expanded-skill','original-base','unadapted-skill','released-skill'),required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    cfg=read(args.config)
    base,protocol=sha256(args.base),sha256(PROTOCOL)
    require(base==cfg['base_sha256'] and protocol==cfg['protocol_sha256'],'Invalid frozen benchmark inputs')
    expanded=args.role.startswith('expanded')
    use_checkpoint=expanded or args.role=='released-skill'
    require(bool(args.checkpoint)==use_checkpoint,'Wrong checkpoint arguments for benchmark role')
    ckpt=sha256(args.checkpoint) if args.checkpoint else None
    if args.role=='released-skill':
        require(ckpt==cfg['released_skill_sha256'],'Wrong released skill checkpoint')
    task='base' if args.role in ('expanded-base','original-base') else cfg['task']
    command=[sys.executable,'-m','rgb_cube.benchmark','evaluate','--task',task,'--base',str(args.base),
             '--out',str(args.out),'--workers',str(args.workers),'--device',args.device]
    if args.checkpoint:
        command.extend(('--checkpoint',str(args.checkpoint)))
    if expanded:
        command.extend(('--policy','baselines.domain_expansion.policy:build'))
    before=time.monotonic()
    subprocess.run(command,check=True)
    write_json(args.out/'provenance.json',dict(role=args.role,task=task,base_sha256=base,
                checkpoint_sha256=ckpt,protocol_sha256=protocol,command=command,seconds=time.monotonic()-before))


if __name__=='__main__':
    main()
