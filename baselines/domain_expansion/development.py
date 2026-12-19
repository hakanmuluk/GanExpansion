"""Evaluate development resets with the same RGB rollout code as the frozen test."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

from rgb_cube.benchmark import cases, close_state, initialize, run


DEVELOPMENT = {'base': (64100101, 70101), 'waypoint': (64101101, 71101)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(DEVELOPMENT), required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=24)
    args = parser.parse_args()
    if not 0 < args.limit <= 128 or args.workers < 1:
        parser.error('Use between 1 and 128 development cases and at least one worker')
    first, latent = DEVELOPMENT[args.task]
    resets = list(range(first, first + args.limit))
    heldout = {seed for row in cases()['cases'].values() for seed in row['reset_seeds']}
    if set(resets) & heldout:
        raise ValueError('Development and held-out cases overlap')
    options = dict(task=args.task, base=str(args.base), checkpoint=str(args.checkpoint) if args.checkpoint else None,
                   policy='baselines.domain_expansion.policy:build' if args.checkpoint else None,
                   latent_seed=latent, device=args.device)
    jobs = list(enumerate(resets))
    started = time.monotonic()
    if args.workers == 1:
        initialize(options)
        try:
            records = list(map(run, jobs))
        finally:
            close_state()
    else:
        with mp.get_context('spawn').Pool(args.workers, initializer=initialize, initargs=(options,)) as pool:
            records = list(pool.imap(run, jobs))
            pool.close()
            pool.join()
    if [record['reset_seed'] for record in records] != resets:
        raise ValueError('Development reset membership changed')
    result = dict(task=args.task, successes=sum(bool(row['success']) for row in records), trials=len(records),
                  latent_seed=latent, reset_seeds=resets, development_only=True,
                  seconds=time.monotonic()-started, checkpoint=options['checkpoint'])
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.out / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
