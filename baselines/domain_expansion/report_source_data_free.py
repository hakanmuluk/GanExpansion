"""Compare the source-data-free adaptation with the archived, unchanged Cube results."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from rgb_cube.benchmark import PROTOCOL, cases

from .model import sha256
from .report import ARMS, SOURCE_DATA_FREE_ARMS, pair, read, verify_rows, wilson
from .verify import require


def load_arm(directory, key, task, protocol, receipt, checkpoint):
    root = directory / key
    rows = read(root / 'records.json')
    summary = read(root / 'summary.json')
    provenance = read(root / 'provenance.json')
    verify_rows(rows, protocol[task])
    successes = np.array([int(row['success']) for row in rows])
    require(summary['full_frozen_split'] and summary['task'] == task
            and len(successes) == 256 and successes.sum() == summary['successes'],
            f'Invalid frozen panel for {key}')
    require(provenance['arm'] == key and provenance['task'] == task
            and provenance['base_sha256'] == receipt['base_sha256']
            and provenance['protocol_sha256'] == receipt['protocol_sha256']
            and provenance['checkpoint_sha256'] == checkpoint,
            f'Wrong policy provenance for {key}')
    command = provenance['command']
    require(command[command.index('--workers') + 1] == '3', f'Changed the Colab 3 evaluator worker count for {key}')
    result = dict(successes=int(successes.sum()), trials=len(successes),
                  success_rate=float(successes.mean()),
                  wilson_95=wilson(int(successes.sum()), len(successes)), seconds=provenance['seconds'])
    if task == 'waypoint':
        visited = np.array([row['visited'] for row in rows], dtype=bool)
        placed = np.array([row['released_success'] for row in rows], dtype=bool)
        require(np.array_equal(visited & placed, successes), f'Waypoint success differs from the frozen task definition for {key}')
        result.update(visited=int(visited.sum()), placed=int(placed.sum()))
    return successes, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('run', 'receipt', 'eval', 'full-archive', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    args = parser.parse_args()
    receipt = read(args.receipt)
    config = read(args.run / 'config.json')
    cfg = config['config']
    done = read(args.run / 'DONE.json')
    archive = args.full_archive
    full = read(archive / 'report' / 'results.json')
    previous_receipt = archive / 'evidence/smoke/input_receipt.json'
    released = read(previous_receipt)
    require(sha256(previous_receipt) == full['input_receipt_sha256'],
            'The archived full-baseline receipt differs from the reported run')
    require(receipt.get('source_data_free') is True and 'source' not in receipt
            and receipt['alignment_observations'] == 'target.images' and receipt['training_only'],
            'Expected a target-only input receipt')
    require(sha256(args.receipt) == config['receipt_sha256']
            and sha256(PROTOCOL) == receipt['protocol_sha256'] == full['protocol_sha256'],
            'The input receipt or held-out protocol changed')
    for field in ('base_sha256', 'released_skill_sha256', 'protocol_sha256',
                  'target_updates', 'target_batch', 'target_seed'):
        require(receipt[field] == released[field], f'Comparison changed {field}')
    require({k: v for k, v in receipt['target'].items() if k != 'root'}
            == {k: v for k, v in released['target'].items() if k != 'root'},
            'The full and source-data-free runs did not use the same Waypoint data')
    full_config = read(archive / 'runs/primary/config.json')['config']
    require(cfg == dict(full_config, source_weight=0., source_data_free=True),
            'The source-data-free run changed a shared hyperparameter')

    checkpoint = args.run / f"step_{cfg['steps']:06d}.pt"
    require(done['complete'] and not done['smoke'] and done['source_data_free']
            and done['step'] == cfg['steps'] == done['target_objective_updates']
            and done['target_demonstrations_processed'] == done['alignment_episode_draws'] == cfg['steps'] * cfg['batch']
            and done['source_objective_updates'] == done['source_demonstrations_processed'] == 0
            and done['alignment_observations'] == 'target.images'
            and set(done['parameters_trainable_d']) == {'target'}
            and sha256(checkpoint) == done['checkpoint_sha256'],
            'The completed run does not match the target-only training budget and objective')
    initial = torch.load(args.run / 'pretrained_projected.pt', weights_only=True, map_location='cpu')
    full_initial = torch.load(archive / 'runs/primary/pretrained_projected.pt', weights_only=True, map_location='cpu')
    require(initial['policy'].keys() == full_initial['policy'].keys()
            and all(torch.equal(value, full_initial['policy'][key]) for key, value in initial['policy'].items()),
            'The projected initial policies differ')
    trained = torch.load(checkpoint, weights_only=True, map_location='cpu')
    require(trained['provenance'] == config and trained['step'] == cfg['steps'],
            'Final checkpoint lacks the expected source-data-free provenance')

    with (args.run / 'train.jsonl').open() as train_log:
        logged = [json.loads(line) for line in train_log]
    log_steps = sorted({1, cfg['steps'], *range(cfg['log_every'], cfg['steps'] + 1, cfg['log_every'])})
    require([row['step'] for row in logged] == log_steps, 'Incomplete or duplicated training log')
    for row in logged:
        require(row['source'] == {} and row['source_grad_norm'] == 0
                and math.isfinite(row['loss'])
                and math.isclose(row['alignment']['weighted'], cfg['alignment_weight'] * row['alignment']['raw'], abs_tol=1.e-8)
                and math.isclose(row['loss'], sum(row['target']['weighted'].values()) + row['alignment']['weighted'], abs_tol=1.e-6),
                f"Unexpected loss accounting at update {row['step']}")

    evaluated_projection = sha256(archive / 'evidence/evaluations/diagnostics/pretrained_projected.pt')
    stage_hashes = {
        'A': None, 'B': None,
        'C': evaluated_projection, 'D': evaluated_projection,
        'E': full['checkpoint_sha256'], 'F': full['checkpoint_sha256'],
        'G': receipt['released_skill_sha256'],
        'H': done['checkpoint_sha256'], 'I': done['checkpoint_sha256'],
    }
    protocol = cases()['cases']
    vectors, results = {}, {}
    for key, (task, label) in (ARMS | SOURCE_DATA_FREE_ARMS).items():
        role = key[0]
        directory = args.eval if role in 'HI' else archive / 'evidence/evaluations/eval'
        vectors[role], result = load_arm(directory, key, task, protocol, receipt, stage_hashes[role])
        if role not in 'HI':
            require(result['successes'] == full['arms'][key]['successes'], f'Archived comparison changed for {key}')
        results[key] = dict(label=label, **result)
    contrast_roles = {
        'Base vs original policy': ('A', 'H'),
        'Base vs pretrained projection': ('C', 'H'),
        'Base vs full Domain Expansion': ('E', 'H'),
        'Waypoint acquisition vs pretrained projection': ('D', 'I'),
        'Waypoint vs full Domain Expansion': ('F', 'I'),
        'Waypoint vs released adapter': ('G', 'I'),
    }
    contrasts = {name: pair(vectors[before], vectors[after])
                 for name, (before, after) in contrast_roles.items()}
    forgetting = float(100 * (vectors['A'].mean() - vectors['H'].mean()))
    retention = float(vectors['H'].mean() / vectors['A'].mean())
    mean_success = float((vectors['H'].mean() + vectors['I'].mean()) / 2)

    method_pairs = {
        'Released frozen Base + Waypoint adapter': ('A', 'G'),
        'Full Domain Expansion': ('E', 'F'),
        'Source-data-free Domain Expansion': ('H', 'I'),
    }
    methods = {}
    for name, (base, waypoint) in method_pairs.items():
        methods[name] = dict(base_successes=int(vectors[base].sum()),
                             waypoint_successes=int(vectors[waypoint].sum()),
                             base_success_rate=float(vectors[base].mean()),
                             waypoint_success_rate=float(vectors[waypoint].mean()),
                             base_forgetting_pp=float(100 * (vectors['A'].mean() - vectors[base].mean())),
                             mean_task_success=float((vectors[base].mean() + vectors[waypoint].mean()) / 2))
    data = dict(variant='source-data-free adaptation of Domain Expansion', arms=results, paired=contrasts,
                methods=methods,
                absolute_base_forgetting_percentage_points=forgetting, relative_base_retention=retention,
                mean_task_success=mean_success, training=done, full_baseline_training=full['training'],
                released_waypoint_training=full['released_waypoint_training'], checkpoint_sha256=done['checkpoint_sha256'],
                input_receipt_sha256=config['receipt_sha256'], matched_target_demonstrations=receipt['target']['demonstrations'],
                source_demonstrations=0, protocol_sha256=receipt['protocol_sha256'])
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'results.json').write_text(json.dumps(data, indent=2) + '\n')

    released_minutes = full['released_waypoint_training']['seconds'] / 60
    render = [
        '# Cube Base → Waypoint source-data-free Domain Expansion',
        '',
        'This source-data-free adaptation uses paired RGB views from the original 1,021 Waypoint training demonstrations. '
        'The original Base checkpoint, target split, protocol, and initial projected policy match the full baseline.',
        '',
        'The shared RGB encoder and generator adapt with the original Waypoint BicycleGAN objective on marked observations. '
        'The alignment pass compares the frozen and trainable policies on the corresponding unmarked observation '
        'history with a shared latent draw, the Base subspace, and a mask for valid action coordinates.',
        '',
        r'$$L_{\mathrm{total}}=L_{\mathrm{Waypoint}}+10\,\mathrm{MSE}_{\mathrm{masked}}'
        r'(G_{\theta}(I_{\mathrm{unmarked}},P_{\mathrm{Base}}(M(z))),'
        r'G_{\theta_0}(I_{\mathrm{unmarked}},P_{\mathrm{Base}}(M(z)))).$$',
        '',
        'The original Domain Expansion formulation also uses a source-domain training objective. This adaptation removes it. '
        'Expansion training used zero Base demonstrations, zero cached Base features and zero previous-task replay buffers.',
        '',
        '| Frozen evaluation arm | Success | Wilson 95% interval |',
        '|---|---:|---:|',
    ]
    for result in results.values():
        low, high = (100 * value for value in result['wilson_95'])
        render.append(f"| {result['label']} | {result['successes']}/{result['trials']} "
                      f"({100 * result['success_rate']:.1f}%) | {low:.1f}–{high:.1f}% |")
    render.extend([
        '',
        '| Method | Base | Waypoint | Base forgetting, pp | Mean success |',
        '|---|---:|---:|---:|---:|',
    ])
    for name, values in methods.items():
        render.append(f"| {name} | {values['base_successes']}/256 ({100 * values['base_success_rate']:.1f}%) | "
                      f"{values['waypoint_successes']}/256 ({100 * values['waypoint_success_rate']:.1f}%) | "
                      f"{values['base_forgetting_pp']:+.2f} | {100 * values['mean_task_success']:.1f}% |")
    render.extend([
        '',
        f'Absolute Base forgetting was {forgetting:+.2f} percentage points, with {100 * retention:.1f}% relative Base '
        f'retention and {100 * mean_success:.1f}% mean success across tasks. Positive forgetting denotes a decrease.',
        '',
        '| Paired comparison | Change, pp | Paired bootstrap 95% interval, pp |',
        '|---|---:|---:|',
    ])
    for name, values in contrasts.items():
        low, high = values['paired_bootstrap_95_percentage_points']
        render.append(f"| {name} | {values['delta_percentage_points']:+.2f} | {low:+.2f} to {high:+.2f} |")
    render.extend([
        '',
        'Both new scores use one checkpoint and 256 held-out cases per task. '
        'Intervals quantify scene sampling for this fixed run.',
        '',
        '| Training setup | Waypoint updates | Target draws | Separate Base draws | Training minutes |',
        '|---|---:|---:|---:|---:|',
        f"| Source-data-free expansion | {done['step']:,} | {done['target_demonstrations_processed']:,} | 0 | {done['seconds'] / 60:.1f} |",
        f"| Full Domain Expansion | {full['training']['step']:,} | {full['training']['target_demonstrations_processed']:,} "
        f"| {full['training']['source_demonstrations_processed']:,} | {full['training']['seconds'] / 60:.1f} |",
        f"| Released Waypoint adapter | {full['released_waypoint_training']['step']:,} | {done['target_demonstrations_processed']:,} | 0 | {released_minutes:.1f} |",
        '',
        f"The variant used {done['alignment_episode_draws']:,} aligned histories from the same target draws. "
        f"Peak allocated memory was {done['peak_gpu_allocated_bytes'] / 2**30:.2f} GiB on {done['gpu']}. "
        f"The shared deployment checkpoint contains {done['parameters_inference']:,} parameters "
        f"and occupies {done['checkpoint_bytes'] / 2**20:.1f} MiB. Timings come from separate training sessions.",
        '',
        'The full baseline used the original Base scenes and exact recorded actions with rerendered RGB. '
        'The historical Base render bytes were unavailable for comparison. '
        'Both expansion runs use the original Waypoint RGB bytes, action labels, and episode selections.',
    ])
    (args.out / 'RESULTS.md').write_text('\n'.join(render) + '\n')
    print('\n'.join(render))


if __name__ == '__main__':
    main()
