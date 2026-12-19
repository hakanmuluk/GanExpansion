"""Measure batch-one RGB-to-action latency without simulator rendering."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from visual_cube16.dataset import Episodes
from visual_latent16.policy import Agent

from .policy import build
from .train import write_json


def measure(agent, inputs, warmup, repeat, device, expanded):
    times = []
    for index in range(warmup + repeat):
        base, marked = inputs[index % len(inputs)]
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        if expanded:
            agent.predict(base, marked)
        else:
            agent.predict(base)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        if index >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return dict(samples=len(times), median_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'checkpoint', 'base-data', 'waypoint-data', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--repeat', type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    z = np.random.default_rng(63119).standard_normal(16).astype(np.float32)
    result = dict(device=str(device), warmup=args.warmup, note='batch one with recurrent state; render, reset and simulator excluded')
    if device.type == 'cuda':
        result['gpu'] = torch.cuda.get_device_name(device)
    for task, root in (('base', args.base_data), ('waypoint', args.waypoint_data)):
        dataset = Episodes(root, task)
        episode = dataset[0]
        base = episode['images'][:int(episode['observations'])].numpy()
        marked = episode['own_images'][:len(base)].numpy() if task != 'base' else base
        inputs = list(zip(base, marked))
        if task == 'base':
            original = Agent(args.base, base_z=z, device=str(device))
            result['original_base'] = measure(original, inputs, args.warmup, args.repeat, device, False)
        expanded = build(task=task, base=None, checkpoint=args.checkpoint, device=str(device), base_z=z, skill_z=None)
        result[f'expanded_{task}'] = measure(expanded, inputs, args.warmup, args.repeat, device, True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result)


if __name__ == '__main__':
    main()
