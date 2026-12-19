"""Produce audited fixed-panel comparisons and paired uncertainty estimates."""
import argparse
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np

from rgb_cube.benchmark import PROTOCOL, cases

from .model import sha256


ARMS = {
    'A_original_base': ('base', 'Original Base'),
    'B_original_waypoint': ('waypoint', 'Original Base on Waypoint'),
    'C_projected_base': ('base', 'Pretrained policy with base projection'),
    'D_untrained_waypoint': ('waypoint', 'Pretrained policy with Waypoint projection'),
    'E_expanded_base': ('base', 'Expanded policy on Base'),
    'F_expanded_waypoint': ('waypoint', 'Expanded policy on Waypoint'),
    'G_released_waypoint': ('waypoint', 'Released Waypoint adapter'),
}


SOURCE_DATA_FREE_ARMS = {
    'H_source_data_free_base': ('base', 'Source-data-free expansion on Base'),
    'I_source_data_free_waypoint': ('waypoint', 'Source-data-free expansion on Waypoint'),
}


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denominator
    margin = z * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return [max(0., center - margin), min(1., center + margin)]


def pair(before, after, seed=53913):
    differences = after - before
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(differences), size=(20000, len(differences)))
    loss = int(np.count_nonzero(differences == -1))
    gain = int(np.count_nonzero(differences == 1))
    discordant = loss + gain
    p = min(1., 2 * sum(comb(discordant, k) for k in range(min(loss, gain) + 1)) / 2 ** discordant)
    return dict(delta_percentage_points=float(100 * differences.mean()),
                paired_bootstrap_95_percentage_points=(100 * np.quantile(differences[indices].mean(1), [.025, .975])).tolist(),
                original_only_success=loss, comparison_only_success=gain, exact_mcnemar_p=p)


def verify_rows(rows, expected):
    if [row['reset_seed'] for row in rows] != expected['reset_seeds']:
        raise ValueError('Result does not cover the frozen resets in order')
    for i, row in enumerate(rows):
        rng = np.random.default_rng(np.random.SeedSequence([expected['latent_seed'], i, 0, 1616]))
        draws = rng.standard_normal((2, 16)).astype(np.float32)
        if row['code_index'] != 0 or not np.array_equal(draws, np.asarray([row['base_z'], row['skill_z']])):
            raise ValueError('Result used a different latent draw')


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--latency', type=Path, help='Optional measured batch-one GPU latency JSON')
    parser.add_argument('--reference-training', type=Path, help='Optional archived released Waypoint runtime record')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    done, receipt, diagnostics = read(args.run / 'DONE.json'), read(args.receipt), read(args.diagnostics)
    if not done['complete'] or done['smoke'] or sha256(PROTOCOL) != receipt['protocol_sha256']:
        raise ValueError('Provide a completed full run and the verified public protocol')
    run_config = read(args.run / 'config.json')
    cfg = run_config['config']
    if run_config['receipt_sha256'] != sha256(args.receipt):
        raise ValueError('The archived input receipt differs from the one bound to training')
    checkpoint = args.run / f"step_{done['step']:06d}.pt"
    if done['step'] != cfg['steps'] or sha256(checkpoint) != done['checkpoint_sha256']:
        raise ValueError('The evaluated training milestone is not the verified full-budget final checkpoint')
    protocol = cases()['cases']
    outcomes, results, hashes = {}, {}, {}
    for key, (task, label) in ARMS.items():
        path = args.eval / key
        summary, rows = read(path / 'summary.json'), read(path / 'records.json')
        verify_rows(rows, protocol[task])
        outcome = np.asarray([int(row['success']) for row in rows])
        if not summary['full_frozen_split'] or summary['task'] != task or outcome.sum() != summary['successes']:
            raise ValueError(f'Evaluation summary mismatch: {key}')
        provenance = read(path / 'provenance.json')
        if (provenance['base_sha256'] != receipt['base_sha256']
                or provenance['protocol_sha256'] != receipt['protocol_sha256']
                or provenance['arm'] != key or provenance['task'] != task):
            raise ValueError(f'Evaluation provenance mismatch for {key}')
        hashes[key] = provenance.get('checkpoint_sha256')
        outcomes[key] = outcome
        results[key] = dict(label=label, successes=int(outcome.sum()), trials=len(outcome), success_rate=float(outcome.mean()),
                            wilson_95=wilson(int(outcome.sum()), len(outcome)), seconds=provenance['seconds'])
        if task == 'waypoint':
            visited = np.asarray([row['visited'] for row in rows], dtype=bool)
            placed = np.asarray([row['released_success'] for row in rows], dtype=bool)
            results[key]['waypoint_checks'] = dict(visited=int(visited.sum()), placed=int(placed.sum()),
                                                   visited_only=int((visited & ~placed).sum()),
                                                   placed_only=int((placed & ~visited).sum()),
                                                   neither=int((~visited & ~placed).sum()))
    if not hashes['C_projected_base'] or hashes['C_projected_base'] != hashes['D_untrained_waypoint']:
        raise ValueError('Before-training metrics must use the same projected checkpoint')
    if hashes['E_expanded_base'] != hashes['F_expanded_waypoint'] or hashes['E_expanded_base'] != done['checkpoint_sha256']:
        raise ValueError('Both expanded tasks require the very same verified trained checkpoint')
    if hashes['G_released_waypoint'] != receipt['released_skill_sha256']:
        raise ValueError('Wrong released Waypoint comparator')
    A, B, C, D, E, F, G = (outcomes[key] for key in ARMS)
    comparisons = {
        'projection_change': pair(A, C), 'additional_training_change': pair(C, E),
        'overall_base_change': pair(A, E), 'waypoint_gain_vs_original': pair(B, F),
        'waypoint_gain_vs_untrained': pair(D, F), 'waypoint_delta_vs_released': pair(G, F),
    }
    rng = np.random.default_rng(53914)
    indices = rng.integers(len(A), size=(20000, len(A)))
    old_draw = A[indices].mean(1)
    new_draw = E[indices].mean(1)
    wp_draw = F[rng.integers(len(F), size=(20000, len(F)))].mean(1)
    stats = dict(absolute_forgetting_percentage_points=float(100 * (A.mean() - E.mean())),
                 relative_base_retention=float(E.mean() / A.mean()),
                 relative_base_retention_paired_95=np.quantile(new_draw[old_draw > 0] / old_draw[old_draw > 0], [.025, .975]).tolist(),
                 mean_task_success=float((E.mean() + F.mean()) / 2),
                 mean_task_success_stratified_95=np.quantile((new_draw + wp_draw) / 2, [.025, .975]).tolist())
    source_bytes = sum(row['bytes'] for row in receipt['source']['shards'])
    args.out.mkdir(parents=True, exist_ok=True)
    data = dict(arms=results, paired=comparisons, overall=stats, training=done, source_replay_bytes=source_bytes,
                source_actions_verified=receipt['source']['action_episodes_verified'], checkpoint_sha256=done['checkpoint_sha256'],
                input_receipt_sha256=run_config['receipt_sha256'], protocol_sha256=receipt['protocol_sha256'],
                target_demonstrations=receipt['target']['demonstrations'], source_demonstrations=receipt['source']['demonstrations'],
                exact_original_target_hdf5=receipt['target']['exact_original_hdf5'],
                exact_original_source_hdf5=receipt['source']['exact_original_hdf5'])
    if args.latency:
        data['latency'] = read(args.latency)
    if args.reference_training:
        data['released_waypoint_training'] = read(args.reference_training)
    (args.out / 'results.json').write_text(json.dumps(data, indent=2) + '\n')
    render = ['# Cube Base → Waypoint Domain Expansion', '',
              'Both expanded tasks use the same shared checkpoint. The published test protocol supplies 256 held-out cases per task.', '',
              '| Arm | Success | Wilson 95% interval | Eval seconds |', '|---|---:|---:|---:|']
    for row in results.values():
        lo, hi = (100 * value for value in row['wilson_95'])
        render.append(f"| {row['label']} | {row['successes']}/{row['trials']} ({100 * row['success_rate']:.1f}%) | {lo:.1f}–{hi:.1f}% | {row['seconds']:.1f} |")
    render.extend(['', 'The Waypoint benchmark requires a waypoint visit and a stable placement at the goal.', '',
                   '| Waypoint arm | Visited | Placed | Visited only | Placed only | Neither |',
                   '|---|---:|---:|---:|---:|---:|'])
    for row in results.values():
        if 'waypoint_checks' in row:
            checks = row['waypoint_checks']
            render.append(f"| {row['label']} | {checks['visited']} | {checks['placed']} | "
                          f"{checks['visited_only']} | {checks['placed_only']} | {checks['neither']} |")
    render.extend(['', f"Absolute Base forgetting was {stats['absolute_forgetting_percentage_points']:+.2f} percentage points. "
                   f"Base retention was {100 * stats['relative_base_retention']:.1f}% of the original success rate. "
                   f"The mean success across the two tasks was {100 * stats['mean_task_success']:.1f}%.", '',
                   '| Paired contrast | Delta, pp | Paired bootstrap 95%, pp | Exact McNemar p |',
                   '|---|---:|---:|---:|'])
    for name, row in comparisons.items():
        lo, hi = row['paired_bootstrap_95_percentage_points']
        render.append(f"| {name.replace('_', ' ')} | {row['delta_percentage_points']:+.2f} | {lo:+.2f} to {hi:+.2f} | {row['exact_mcnemar_p']:.5g} |")
    render.extend(['', f"The run used {done['step']:,} joint updates on {done['gpu']}, processed "
                   f"{done['target_demonstrations_processed']:,} target and {done['source_demonstrations_processed']:,} source episode draws, "
                   f"at batch {cfg['batch']} per domain with target seed {cfg['seed']}, and took {done['seconds'] / 60:.1f} training minutes. "
                   f"Peak allocated GPU memory was "
                   f"{done['peak_gpu_allocated_bytes'] / 2**30:.2f} GiB. Source replay occupied {source_bytes / 2**30:.2f} GiB.", '',
                   f"Deployment uses {done['parameters_inference']:,} parameters and a {done['checkpoint_bytes'] / 2**20:.1f} MiB checkpoint. "
                   f"Training updates {done['parameters_trainable_ge']:,} shared vision, synthesis, and posterior parameters "
                   f"and {sum(done['parameters_trainable_d'].values()):,} critic parameters. It temporarily retains a frozen teacher of "
                   f"{done['frozen_teacher_bytes'] / 2**20:.1f} MiB. Each reserved direction stores "
                   f"{done['saved_projection_bytes_per_reserved_direction']} bytes plus its skill assignment and shift.", '',
                   f"The smallest singular value was {diagnostics['selected_singular_values'][0]:.5f}. "
                   f"Before training, the median normalized action RMSE from Base projection was {diagnostics['projected_base']['action_rmse']['percentiles']['median']:.5f}, "
                   f"and the median RMSE from the original +20 shift was {diagnostics['displaced_reference']['action_rmse']['percentiles']['median']:.5f}.", '',
                   f"The target data are the {receipt['target']['demonstrations']:,} byte-verified archived Waypoint demonstrations. "
                   f"Source replay used the {receipt['source']['demonstrations']:,} original Base demonstrations.",
                   'Reported confidence intervals quantify scene sampling for this fixed training run. The compute budget includes extra source training and replay alignment.', '',
                   'The exact per-reset outcomes and evaluated weight identities are kept beside the evaluation summaries.'])
    if receipt['source']['exact_original_hdf5']:
        render.extend(['', 'The archived Base source observations match the original rendered shard hashes.'])
    else:
        render.extend(['', 'The Base RGB was reconstructed by replaying the original scenes and recorded controls. '
                       'The historical rendered Base files were unavailable for a byte-level comparison.'])
    if args.latency:
        render.extend(['', '| Batch-one GPU policy | Median RGB-to-action latency | P95 |', '|---|---:|---:|'])
        for model in ('original_base', 'expanded_base', 'expanded_waypoint'):
            row = data['latency'][model]
            render.append(f"| {model.replace('_', ' ')} | {row['median_ms']:.2f} ms | {row['p95_ms']:.2f} ms |")
        render.append('This timing excludes rendering and simulator steps.')
    if args.reference_training:
        reference = data['released_waypoint_training']
        render.extend(['', f"The archived released Waypoint adapter log recorded {reference['seconds'] / 60:.1f} minutes "
                       f"at update {reference['step']:,}. That run used the original frozen-base visual cache and no source replay. "
                       'The wall-clock times come from separate training sessions.'])
    (args.out / 'RESULTS.md').write_text('\n'.join(render) + '\n')
    print('\n'.join(render))


if __name__ == '__main__':
    main()
