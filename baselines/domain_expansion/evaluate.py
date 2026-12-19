"""Run an arm of the original Cube benchmark and record the checkpoint identity."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from rgb_cube.benchmark import PROTOCOL

from .model import sha256
from .report import ARMS, SOURCE_DATA_FREE_ARMS
from .train import read, write_json
from .verify import CONFIG, require


def main():
    arms = ARMS | SOURCE_DATA_FREE_ARMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=tuple(arms), required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='Root directory holding the distinct evaluation arms')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = read(args.config)
    base_hash = sha256(args.base)
    protocol_hash = sha256(PROTOCOL)
    require(base_hash == cfg['base_sha256'] and protocol_hash == cfg['protocol_sha256'],
            'The final benchmark requires the released Cube Base and frozen protocol')
    role = args.arm[0]
    if (role not in 'AB') != bool(args.checkpoint):
        parser.error('Use an expanded or released Waypoint checkpoint for arms C through I')
    checkpoint_hash = sha256(args.checkpoint) if args.checkpoint else None
    if role == 'G':
        require(checkpoint_hash == cfg['released_skill_sha256'], 'Expected the released Waypoint adapter')
    task, _ = arms[args.arm]
    workers = args.workers if args.workers is not None else (3 if role in 'HI' else 2)
    out = args.out / args.arm
    command = [sys.executable, '-m', 'rgb_cube.benchmark', 'evaluate', '--task', task,
               '--base', str(args.base), '--out', str(out), '--workers', str(workers), '--device', args.device]
    if args.checkpoint:
        command.extend(('--checkpoint', str(args.checkpoint)))
    if role in 'CDEFHI':
        command.extend(('--policy', 'baselines.domain_expansion.policy:build'))
    before = time.monotonic()
    subprocess.run(command, check=True)
    write_json(out / 'provenance.json', dict(arm=args.arm, task=task, base_sha256=base_hash,
                                            checkpoint_sha256=checkpoint_hash, protocol_sha256=protocol_hash,
                                            command=command, seconds=time.monotonic() - before))


if __name__ == '__main__':
    main()
