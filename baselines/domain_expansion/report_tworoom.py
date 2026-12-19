"""Audit independent TwoRoom domain expansions on the frozen confirmation panel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .model import sha256
from .report import pair, wilson
from .train import read
from .verify import require


def evaluation(path, task, role, cfg, protocol, expected_checkpoint):
    report = read(path)
    require(report['task'] == task and report['role'] == role and report['split'] == 'heldout' and
            report['marker_appearance'] == 'fill' and report['protocol_sha256'] == cfg['protocol_sha256'] and
            report['base_sha256'] == cfg['base_sha256'] and report['checkpoint_sha256'] == expected_checkpoint,
            f'Incorrect native held-out evaluation provenance: {path}')
    panel = protocol['splits']['heldout'][task]
    rows = report['results']
    require(len(rows) == len(panel['cases']) == 256, 'Incomplete frozen panel')
    for index, (row, case) in enumerate(zip(rows, panel['cases'])):
        rng = np.random.default_rng(np.random.SeedSequence([panel['latent_seed'], index, 0, 1616]))
        draws = rng.standard_normal((2, 16)).astype(np.float32)
        require(row['reset_seed'] == case['reset_seed'] and row['cross_room'] == case['cross_room'] and
                np.array_equal(draws[0], np.asarray(row['base_z'])) and
                np.array_equal(draws[1], np.asarray(row['private_z'])), 'Frozen case or latent schedule changed')
        require(not row['strict'] or row['success'], 'Incorrect strict success accounting')
    values = np.asarray([int(row['success']) for row in rows])
    counts = dict(successes=int(values.sum()), trials=256, rate=float(values.mean()),
                  strict_successes=sum(row['strict'] for row in rows),
                  same_room_successes=sum(row['success'] for row in rows if not row['cross_room']),
                  cross_room_successes=sum(row['success'] for row in rows if row['cross_room']),
                  wilson_95=wilson(int(values.sum()), 256), seconds=report['seconds'])
    require(report['all']['successes'] == counts['successes'] and
            report['all']['strict_successes'] == counts['strict_successes'] and
            report['same_room']['successes'] == counts['same_room_successes'] and
            report['cross_room']['successes'] == counts['cross_room_successes'],
            'Native TwoRoom success summary differs from per-case records')
    return values, counts


def verified_training(path, cfg, variant):
    config = read(path/'primary/config.json')
    done = read(path/'primary/DONE.json')
    receipt = read(path/'input_receipt.json')
    target = receipt['target']
    actual = cfg if variant == 'full' else dict(cfg, source_weight=0., source_data_free=True)
    require(config['config'] == actual and config['receipt_sha256'] == sha256(path/'input_receipt.json') and
            receipt['training_only'] and receipt['base_sha256'] == cfg['base_sha256'] and
            receipt['released_skill_sha256'] == cfg['released_skill_sha256'] and
            receipt['protocol_sha256'] == cfg['protocol_sha256'] and
            target['historical_manifest_sha256'] == cfg['target_manifest_sha256'] and
            target['reconstruction_recipe_sha256'] == cfg['target_reconstruction_recipe_sha256'] and
            target['original_training_index_membership_verified'] and target['historical_per_shard_counts_verified'] and
            target['demonstrations'] == cfg['target_demonstrations'], 'Wrong matched original target reconstruction')
    updates = cfg['steps']
    require(done['complete'] and not done['smoke'] and done['step'] == updates and
            done['target_demonstrations_processed'] == updates * cfg['batch'], 'Incomplete matched target budget')
    if variant == 'full':
        source = receipt['source']
        require(done['source_demonstrations_processed'] == updates * cfg['batch'] and
                source['historical_manifest_sha256'] == cfg['source_manifest_sha256'] and
                source['original_training_index_membership_verified'] and source['historical_per_shard_counts_verified'] and
                source['demonstrations'] == cfg['source_demonstrations'], 'Wrong full original Base replay')
    else:
        proof = read(path/'ISOLATION.json')
        require(proof['isolated'] and proof['uid'] == 65534 and not proof['base_dataset_visible'] and
                receipt['source_data_free'] and 'source' not in receipt and done['source_objective_updates'] == 0 and
                done['source_demonstrations_processed'] == 0 and
                done['alignment_episode_draws'] == updates * cfg['batch'], 'Source-data-free isolation failed')
    checkpoint = path/'primary'/f'step_{updates:06d}.pt'
    require(sha256(checkpoint) == done['checkpoint_sha256'], 'Final checkpoint bytes changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    recovery = torch.load(path/'primary/resume.pt', map_location='cpu', weights_only=True)
    require(saved['step'] == recovery['step'] == updates and saved['provenance'] == recovery['provenance'] == config and
            saved['assignments'] == cfg['assignments'] and saved['shifts'] == cfg['shifts'] and
            set(saved['policy']) == set(recovery['policy']) and
            all(torch.equal(value, recovery['policy'][key]) for key, value in saved['policy'].items()),
            'Final optimizer recovery differs from the evaluated policy')
    roles = {'target', 'source'} if variant == 'full' else {'target'}
    require(set(recovery['streams']) == set(recovery['optimizer_d']) == roles and
            all(key in recovery for key in ('optimizer', 'rng', 'cuda_rng', 'encoder')),
            'Incomplete optimizer or source-free stream state')
    journal = [json.loads(line) for line in (path/'primary/train.jsonl').read_text().splitlines()]
    require([row['step'] for row in journal] == [1, *range(cfg['log_every'], updates+1, cfg['log_every'])],
            'Training updates were omitted or duplicated')
    for row in journal:
        amount = sum(row['target']['weighted'].values())
        if variant == 'full':
            amount += sum(row['source']['weighted'].values())
        else:
            require(row['source'] == {} and row['source_grad_norm'] == 0 and
                    math.isclose(row['alignment']['weighted'], cfg['alignment_weight']*row['alignment']['raw'], abs_tol=1e-8),
                    'Unexpected source training term')
            amount += row['alignment']['weighted']
        require(math.isfinite(row['loss']) and math.isclose(row['loss'], amount, abs_tol=1e-5),
                'Loss accounting differs from the matched Cube objective')
    initial = torch.load(path/'primary/pretrained_projected.pt', map_location='cpu', weights_only=True)['policy']
    return receipt, done, initial


def compare(root, task, protocol):
    cfg = read(root/'GanExpansion/baselines/domain_expansion'/f'tworoom_{task}.json')
    path = root/'runs'/task
    full, ft, fi = verified_training(path/'full', cfg, 'full')
    free, st, si = verified_training(path/'source_data_free', cfg, 'source_data_free')
    require({k:v for k,v in full['target'].items() if k != 'root'} ==
            {k:v for k,v in free['target'].items() if k != 'root'}, 'The variants did not share identical reconstructed target bytes')
    require(fi.keys() == si.keys() and all(torch.equal(v,si[k]) for k,v in fi.items()),
            'The two variants initialized different shared model tensors')
    original, oi = evaluation(path/'references/original-base.json', 'base', 'original-base', cfg, protocol, None)
    unadapted, ui = evaluation(path/'references/unadapted-skill.json', task, 'unadapted-skill', cfg, protocol, None)
    adapter, ai = evaluation(path/'references/released-skill.json', task, 'released-skill', cfg, protocol, cfg['released_skill_sha256'])
    fb, fbi = evaluation(path/'full/eval/expanded-base.json', 'base', 'expanded-base', cfg, protocol, ft['checkpoint_sha256'])
    fs, fsi = evaluation(path/'full/eval/expanded-skill.json', task, 'expanded-skill', cfg, protocol, ft['checkpoint_sha256'])
    sb, sbi = evaluation(path/'source_data_free/eval/expanded-base.json', 'base', 'expanded-base', cfg, protocol, st['checkpoint_sha256'])
    ss, ssi = evaluation(path/'source_data_free/eval/expanded-skill.json', task, 'expanded-skill', cfg, protocol, st['checkpoint_sha256'])
    scores = {'Our frozen Base + adapter': {'base':oi, 'skill':ai},
              'Full Domain Expansion': {'base':fbi, 'skill':fsi},
              'Source-data-free Domain Expansion': {'base':sbi, 'skill':ssi}}
    for row in scores.values():
        row['base_forgetting_pp'] = float(100*(original.mean()-row['base']['rate']))
        row['skill_acquisition_pp'] = float(100*(row['skill']['rate']-unadapted.mean()))
        row['mean_success'] = (row['base']['rate']+row['skill']['rate'])/2
    verification = {key: full['target'][key] for key in ('demonstrations','shard_count','historical_hdf5_matches',
                    'exact_original_hdf5','exact_original_action_labels','historical_per_shard_counts_verified')}
    source = {key: full['source'][key] for key in ('demonstrations','shard_count','historical_hdf5_matches','exact_original_hdf5')}
    source_digests = [row['sha256'] for row in full['source']['shards']]
    result = dict(task=task, training=dict(full=ft,source_data_free=st), target_verification=verification,
                  source_verification=source, source_digests=source_digests, references=dict(base=oi,unadapted_skill=ui,adapter=ai),
                  scores=scores, paired=dict(full_base_vs_original=pair(original,fb), free_base_vs_original=pair(original,sb),
                  full_skill_vs_adapter=pair(adapter,fs),free_skill_vs_adapter=pair(adapter,ss),
                  free_base_vs_full=pair(fb,sb),free_skill_vs_full=pair(fs,ss),
                  full_skill_vs_unadapted=pair(unadapted,fs),free_skill_vs_unadapted=pair(unadapted,ss)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--task', choices=('keepout','waypoint'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.study_root/'inputs/protocol/confirmation.json')
    tasks = [args.task] if args.task else ['keepout','waypoint']
    results = {task:compare(args.study_root,task,protocol) for task in tasks}
    if len(tasks)==2:
        require(results['keepout']['source_digests']==results['waypoint']['source_digests'],
                'Full variants in the two tasks did not use the same original Base reconstruction')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    lines = ['# Independent TwoRoom Domain Expansion comparisons','',
             'Each variant starts from the same released 5,000-update TwoRoom Base. The style-space projection, '
             'losses and alignment weight follow the matched Cube Domain Expansion baseline. '
             'Each task has its own single learned shared checkpoint and uses its released adapter’s selected '
             'update count, original batch size and frozen balanced 256-case confirmation panel.','']
    for task,result in results.items():
        data=result['target_verification']
        source=result['source_verification']
        lines.extend([f'## {task}', '',
            f"Target data: {data['demonstrations']:,} demonstrations, {data['historical_hdf5_matches']}/{data['shard_count']} historical HDF5 hashes. "
            f"Base replay: {source['demonstrations']:,} demonstrations, {source['historical_hdf5_matches']}/{source['shard_count']} historical HDF5 hashes. "
            'Both variants used the same exact reconstructed target bytes. The archived historical shard counts, control counts and rejected-attempt counts were verified.',
            '', '| Method | Base | Skill | Base strict | Skill strict | Mean success |', '|---|---:|---:|---:|---:|---:|'])
        for method,row in result['scores'].items():
            b,s=row['base'],row['skill']
            lines.append(f"| {method} | {b['successes']}/256 ({100*b['rate']:.1f}%) | {s['successes']}/256 ({100*s['rate']:.1f}%) | "
                         f"{b['strict_successes']}/256 | {s['strict_successes']}/256 | {100*row['mean_success']:.1f}% |")
        lines.extend(['','| Variant | Updates | Target draws | Base draws | Training minutes | GPU |','|---|---:|---:|---:|---:|---|'])
        for variant,row in result['training'].items():
            lines.append(f"| {variant} | {row['step']:,} | {row['target_demonstrations_processed']:,} | "
                         f"{row['source_demonstrations_processed']:,} | {row['seconds']/60:.1f} | {row['gpu']} |")
        lines.extend(['','| Paired contrast | Change (percentage points) | 95% paired bootstrap interval |','|---|---:|---:|'])
        for contrast,row in result['paired'].items():
            lo,hi=row['paired_bootstrap_95_percentage_points']
            lines.append(f"| {contrast.replace('_',' ')} | {row['delta_percentage_points']:+.2f} | {lo:+.2f} to {hi:+.2f} |")
        lines.append('')
    (args.out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
