"""Independently audit archived inference and full optimizer checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from .report import audit, sha256


def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--primary-only', action='store_true')
    parser.add_argument('--receipt', type=Path, help='Verified input receipt for local runs')
    args = parser.parse_args()
    torch.set_num_threads(2)
    results, primary, study = audit(args.archive, args.primary_only, args.receipt)
    verified = []
    for row in results:
        path = args.archive / 'runs' / row['name']
        selected = torch.load(path/'primary/step_003000.pt', map_location='cpu', weights_only=False)
        assert selected['step'] == 3000 and selected['task'] == 'waypoint'
        assert selected['info']['args']['seed'] == row['seed']
        assert selected['info']['adapter_config']['rank'] == row['rank']
        assert selected['info'].get('waypoint_ablation_mode','rank') == row['mode']
        assert sha256(path/'primary/step_003000.pt') == row['checkpoint_sha256']
        resume = path/'primary/latest.pt'
        if row['reference']:
            assert not resume.exists()
            optimizer = 'released inference reference; separate reproduction archives its own optimizer'
        else:
            checkpoint = torch.load(resume, map_location='cpu', weights_only=False)
            assert checkpoint['step'] == 3000
            assert checkpoint['info']['args']['seed'] == row['seed']
            assert same_state(selected['model'],checkpoint['model'])
            assert same_state(selected['model'],checkpoint['raw_model'])
            for key in ('optimizer','optimizer_d','batches','torch_rng','cuda_rng','python_rng'):
                assert key in checkpoint
            assert checkpoint['optimizer']['state'] and checkpoint['optimizer_d']['state']
            optimizer = 'exact state matching raw evaluated checkpoint'
            del checkpoint
        snapshots = []
        for recovery in sorted((path/'recovery').glob('step_*.pt')):
            step = int(recovery.stem.split('_')[1])
            checkpoint = torch.load(recovery,map_location='cpu',weights_only=False)
            assert checkpoint['step'] == step and checkpoint['info']['args']['seed'] == row['seed']
            assert checkpoint['info']['adapter_config']['rank'] == row['rank']
            assert checkpoint['info'].get('waypoint_ablation_mode','rank') == row['mode']
            snapshots.append(step)
            del checkpoint
        verified.append(dict(run=row['name'],seed=row['seed'],rank=row['rank'],mode=row['mode'],
                             successes=row['successes'],trials=256,checkpoint_sha256=row['checkpoint_sha256'],
                             optimizer=optimizer,verified_recovery_steps=snapshots))
        print('Verified checkpoint, evaluation and resume:',row['name'],flush=True)
        del selected
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(complete=not args.primary_only,primary_only=args.primary_only,
        primary_count=len(primary),run_count=len(verified),
        extra_decision=study['extra_decision'],all_runs=verified),indent=2)+'\n')
    print('Independent audit complete:',len(verified),'runs.')


if __name__=='__main__':
    main()
