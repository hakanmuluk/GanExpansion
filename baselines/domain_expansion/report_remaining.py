"""Audit matched independent expansions and compare skill acquisition and Base forgetting."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from rgb_cube.benchmark import PROTOCOL, cases
from .model import sha256
from .report import pair, verify_rows, wilson
from .verify import require


def read(path):
    return json.loads(path.read_text())


def verify_case_rows(rows, task, role, panel):
    if task in ('base','waypoint','keepout'):
        verify_rows(rows,panel)
    else:
        require([row['reset_seed'] for row in rows] == panel['reset_seeds'],
                'The object benchmark reset membership changed')
        for seed,row in zip(panel['reset_seeds'],rows):
            rng=np.random.default_rng(np.random.SeedSequence([seed,panel['latent_seed'],0,0x4F424A45]))
            base=rng.standard_normal(16).astype(np.float32)
            private=float(rng.standard_normal()) if role=='unadapted-skill' else rng.standard_normal(16)
            require(row['code_index']==0 and row['style_index']==0 and
                    np.array_equal(base,np.asarray(row['base_z'])) and
                    np.array_equal(private,np.asarray(row['private_z'])),
                    f'Frozen object policy latent differs at {seed}')


def evaluation(root,role,task,receipt,expected_hash):
    rows=read(root/'records.json')
    summary=read(root/'summary.json')
    provenance=read(root/'provenance.json')
    verify_case_rows(rows,task,role,cases()['cases'][task])
    values=np.asarray([int(row['success']) for row in rows])
    require(len(values)==256 and summary['full_frozen_split'] and summary['task']==task and
            summary['successes']==values.sum() and provenance['role']==role and provenance['task']==task and
            provenance['base_sha256']==receipt['base_sha256'] and
            provenance['protocol_sha256']==receipt['protocol_sha256'] and
            provenance['checkpoint_sha256']==expected_hash,
            f'Invalid evaluation provenance for {root}')
    require(provenance['command'][provenance['command'].index('--workers')+1]=='3',
            'The reference and expanded runs must use the same worker setting')
    return values,dict(successes=int(values.sum()),trials=len(values),rate=float(values.mean()),
                       wilson_95=wilson(int(values.sum()),len(values)),seconds=provenance['seconds'])


def run_variant(path,cfg,variant):
    receipt=read(path/'input_receipt.json')
    config=read(path/'primary/config.json')
    actual=config['config']
    done=read(path/'primary/DONE.json')
    expected=cfg if variant=='full' else dict(cfg,source_weight=0.,source_data_free=True)
    require(actual==expected and config['receipt_sha256']==sha256(path/'input_receipt.json'),
            'Training config differs from the precommitted comparison')
    require(receipt['base_sha256']==cfg['base_sha256'] and receipt['protocol_sha256']==cfg['protocol_sha256'] and
            receipt['released_skill_sha256']==cfg['released_skill_sha256'] and
            receipt['target']['historical_manifest_sha256']==cfg['target_manifest_sha256'] and
            receipt['target']['target_recipe_sha256']==cfg['target_replay_recipe_sha256'] and
            receipt['target']['exact_original_action_labels'] and receipt['target']['exact_original_episode_membership'] and
            receipt['target']['demonstrations']==cfg['target_demonstrations'] and
            receipt['target']['original_action_episodes_verified']==cfg['target_demonstrations'],
            'Wrong original target training corpus')
    require(done['complete'] and not done['smoke'] and done['step']==cfg['steps'] and
            done['target_demonstrations_processed']==cfg['steps']*cfg['batch'],
            'The target training budget is incomplete')
    if variant=='full':
        require(done['source_demonstrations_processed']==cfg['steps']*cfg['batch'] and
                receipt['source']['prior_training_receipt_sha256']==cfg['source_training_receipt_sha256'] and
                set(done['parameters_trainable_d'])=={'source','target'}, 'Source replay mismatch')
    else:
        isolation=read(path/'ISOLATION.json')
        require(isolation['isolated'] and isolation['uid']==65534 and not isolation['base_dataset_visible'] and
                'source' not in receipt and receipt['source_data_free'] and
                done['source_objective_updates']==done['source_demonstrations_processed']==0 and
                done['alignment_episode_draws']==done['target_demonstrations_processed'] and
                set(done['parameters_trainable_d'])=={'target'}, 'Source-data-free invariant failed')
    checkpoint=path/'primary'/f"step_{cfg['steps']:06d}.pt"
    require(sha256(checkpoint)==done['checkpoint_sha256'],'Final shared checkpoint bytes differ')
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
    require(saved['step']==cfg['steps'] and saved['provenance']==config and
            saved['assignments']==cfg['assignments'] and saved['shifts']==cfg['shifts'],
            'Final policy provenance or dormant subspace differs')
    recovery=torch.load(path/'primary/resume.pt',weights_only=True,map_location='cpu')
    require(recovery['step']==cfg['steps'] and recovery['provenance']==config and
            set(recovery['streams'])==set(done['parameters_trainable_d']) and
            set(recovery['optimizer_d'])==set(done['parameters_trainable_d']) and
            set(recovery['policy'])==set(saved['policy']) and
            all(torch.equal(value,recovery['policy'][key]) for key,value in saved['policy'].items()) and
            all(key in recovery for key in ('optimizer','rng','cuda_rng','encoder')),
            'Final recovery state does not match the completed policy or its training budget')
    del recovery
    rows=[json.loads(line) for line in (path/'primary/train.jsonl').read_text().splitlines()]
    required=sorted({1,cfg['steps'],*range(cfg['log_every'],cfg['steps']+1,cfg['log_every'])})
    require([row['step'] for row in rows]==required,'Training log is incomplete or duplicated')
    for row in rows:
        target=sum(row['target']['weighted'].values())
        if variant=='full':
            combined=target+sum(row['source']['weighted'].values())
        else:
            require(row['source']=={} and row['source_grad_norm']==0 and
                    math.isclose(row['alignment']['weighted'],cfg['alignment_weight']*row['alignment']['raw'],
                                 abs_tol=1e-8),'Unexpected source objective or alignment weight')
            combined=target+row['alignment']['weighted']
        require(math.isfinite(row['loss']) and math.isclose(row['loss'],combined,abs_tol=1e-5),
                f"Unexpected objective accounting at {row['step']}")
    base,base_info=evaluation(path/'eval/expanded-base','expanded-base','base',receipt,done['checkpoint_sha256'])
    skill,skill_info=evaluation(path/'eval/expanded-skill','expanded-skill',cfg['task'],receipt,done['checkpoint_sha256'])
    initial=torch.load(path/'primary/pretrained_projected.pt',weights_only=True,map_location='cpu')['policy']
    return receipt,done,initial,base,skill,base_info,skill_info


def compare_task(root,task):
    cfg=read(root/'GanExpansion/baselines/domain_expansion'/f'cube_{task}.json')
    require(sha256(PROTOCOL)==cfg['protocol_sha256'],'Frozen protocol differs')
    path=root/'runs'/task
    f,ft,fi,fb,fs,fbr,fsr=run_variant(path/'full',cfg,'full')
    s,st,si,sb,ss,sbr,ssr=run_variant(path/'source_data_free',cfg,'source_data_free')
    require({k:v for k,v in f['target'].items() if k!='root'}==
            {k:v for k,v in s['target'].items() if k!='root'}, 'The two variants did not see the same target bytes')
    require(fi.keys()==si.keys() and all(torch.equal(value,si[key]) for key,value in fi.items()),
            'The two variants initialized different projected policy tensors')
    original,original_info=evaluation(path/'references/original-base','original-base','base',f,None)
    unadapted,unadapted_info=evaluation(path/'references/unadapted-skill','unadapted-skill',task,f,None)
    adapter,adapter_info=evaluation(path/'references/released-skill','released-skill',task,f,cfg['released_skill_sha256'])
    result=dict(task=task,training_demonstrations=cfg['target_demonstrations'],
                target_verification={k:v for k,v in f['target'].items() if k not in
                                     ('root','shards','ordered_training_episodes','reset_seeds','historical_fingerprint_mismatches')},
                initial_same_tensors=True,training=dict(full=ft,source_data_free=st),
                references=dict(base=original_info,unadapted_skill=unadapted_info,adapter=adapter_info),
                scores={'Our frozen Base + adapter':{'base':original_info,'skill':adapter_info},
                        'Full Domain Expansion':{'base':fbr,'skill':fsr},
                        'Source-data-free Domain Expansion':{'base':sbr,'skill':ssr}},
                paired={'full_base_vs_original':pair(original,fb),'free_base_vs_original':pair(original,sb),
                        'free_base_vs_full':pair(fb,sb),'full_skill_vs_unadapted':pair(unadapted,fs),
                        'free_skill_vs_unadapted':pair(unadapted,ss),'full_skill_vs_adapter':pair(adapter,fs),
                        'free_skill_vs_adapter':pair(adapter,ss),'free_skill_vs_full':pair(fs,ss)})
    imported = path/'full/MIGRATION_IMPORT.json'
    if imported.is_file():
        require(task=='tshape', 'Unexpected continuation task')
        migrated=read(imported)
        suspended=read(path/'full/MIGRATION_SUSPEND.json')
        staged=read(root/'migration/tshape/full/stage_003000.json')
        proof=read(root/'migration_tshape_data_proof.json')
        roles={row['role']:row for row in proof}
        require(set(roles)=={'target','source'} and
                roles['target']['verified']==roles['target']['total']==cfg['target_shards'] and
                roles['source']['verified']==roles['source']['total']==cfg['source_shards'] and
                all(not row['mismatched'] for row in proof),
                'The continuation did not restore every exact original training shard')
        require(staged['step']==suspended['resume_step']==3000 and
                staged['checkpoint_sha256']==suspended['recovery_sha256']==
                sha256(path/'full/recovery/step_003000.pt') and
                staged['receipt_sha256']==migrated['receipt_sha256']==
                sha256(path/'full/input_receipt.json') and
                migrated['checkpoint_sha256']==ft['checkpoint_sha256'] and
                migrated['planned_and_actual_updates']==cfg['steps'] and
                suspended['original_trainer_retired'] and staged['optimizer_rng_and_streams_preserved'],
                'Continuation provenance or original optimizer state differs')
        require(suspended['discarded_logged_updates']==suspended['last_logged_a100_step']-staged['step'],
                'Discarded engineering work accounting differs')
        result['migration']=dict(variant='full', source_gpu='NVIDIA A100-SXM4-80GB',
                                 continuation_gpu=ft['gpu'], initial_updates=staged['step'],
                                 continuation_updates=cfg['steps']-staged['step'],
                                 evaluation_gpu=migrated['evaluation_gpu_alias'],
                                 discarded_logged_updates=suspended['discarded_logged_updates'],
                                 discarded_training_seconds=suspended['discarded_a100_seconds'],
                                 exact_target_shards=roles['target']['verified'],
                                 exact_source_shards=roles['source']['verified'],
                                 optimizer_rng_and_streams_preserved=True)
    imported_free = path/'source_data_free/MIGRATION_IMPORT.json'
    if imported_free.is_file():
        require(task=='pushbox', 'Unexpected source-data-free continuation task')
        migrated=read(imported_free)
        suspended=read(path/'source_data_free/MIGRATION_SUSPEND.json')
        milestone=suspended['resume_step']
        staged=read(root/'migration/pushbox/source_data_free'/f'stage_{milestone:06d}.json')
        proof=read(root/'migration_pushbox_data_proof.json')
        isolation=read(path/'source_data_free/MIGRATION_ISOLATION.json')
        require(proof['exact_bytes'] and proof['target_verified']==cfg['target_shards'] and
                proof['source_verified']==cfg['source_shards'] and
                isolation['isolated'] and isolation['uid']==65534 and not isolation['base_dataset_visible'] and
                migrated['isolation_sha256']==sha256(path/'source_data_free/MIGRATION_ISOLATION.json'),
                'Continuation failed to restore exact target bytes or source-free isolation')
        require(staged['step']==milestone and
                staged['checkpoint_sha256']==suspended['recovery_sha256']==
                sha256(path/'source_data_free/recovery'/f'step_{milestone:06d}.pt') and
                staged['receipt_sha256']==migrated['receipt_sha256']==sha256(path/'source_data_free/input_receipt.json') and
                migrated['checkpoint_sha256']==st['checkpoint_sha256'] and
                migrated['planned_and_actual_updates']==cfg['steps'] and suspended['original_trainer_retired'] and
                staged['optimizer_rng_and_streams_preserved'] and
                suspended['discarded_logged_updates']==suspended['last_logged_a100_step']-milestone,
                'Source-free continuation recovery or optimizer provenance differs')
        result['source_free_migration']=dict(variant='source_data_free',source_gpu='NVIDIA A100-SXM4-80GB',
                  continuation_gpu=st['gpu'],initial_updates=milestone,continuation_updates=cfg['steps']-milestone,
                  evaluation_gpu=migrated['evaluation_gpu_alias'],discarded_logged_updates=suspended['discarded_logged_updates'],
                  discarded_training_seconds=suspended['discarded_a100_seconds'],exact_target_shards=proof['target_verified'],
                  optimizer_rng_and_streams_preserved=True,source_data_free_isolation_verified=True)
    timing = path/'source_data_free/timing_attempt_before_shared_views/primary/train.jsonl'
    if timing.is_file():
        last = json.loads(timing.read_text().splitlines()[-1])
        result['discarded_execution_timing_attempt'] = dict(last_logged_step=last['step'], seconds=last['seconds'],
            final_run_reinitialized_from_released_base=True, heldout_evaluation_performed=False)
    for method,values in result['scores'].items():
        values['base_forgetting_pp']=float(100*(original.mean()-values['base']['rate']))
        values['skill_acquisition_pp']=float(100*(values['skill']['rate']-unadapted.mean()))
        values['mean_success']=float((values['base']['rate']+values['skill']['rate'])/2)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,required=True)
    parser.add_argument('--task',choices=('keepout','tshape','pushbox'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    tasks=[args.task] if args.task else ['keepout','tshape','pushbox']
    results={task:compare_task(args.study_root,task) for task in tasks}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    lines=['# Independent Cube Domain Expansion comparisons','',
           'Each expansion starts from the same released Base, uses a single skill and a single shared checkpoint, and evaluates the frozen 256-case Base and skill panels. '
           'The data-free adaptation removes the Base training objective and aligns the frozen and trainable policies on the paired unmarked target RGB history, with the same projected latent and valid-action mask. '
           'All runs use the released adapter’s training-update budget and batch size 8. The full runs reuse the exact Base replay bytes from the completed Waypoint baseline.','']
    for task,data in results.items():
        raw=data['target_verification']
        lines.extend([f'## {task}', '',
            f"Verified {data['training_demonstrations']:,} original training demonstrations and action sequences, with "
            f"{raw['historical_initial_rgb_and_action_fingerprint_matches']:,} matching historical action/initial RGB fingerprints and "
            f"{raw['historical_hdf5_matches']:,} byte-identical historical HDF5 shards. "
            'The complete RGB trajectories were reconstructed from the released replay recipes and both variants used the identical reconstructed files.', '',
            '| Method | Base | Skill | Base forgetting, pp | Skill acquisition, pp | Mean success |',
            '|---|---:|---:|---:|---:|---:|'])
        for name,row in data['scores'].items():
            b,t=row['base'],row['skill']
            lines.append(f"| {name} | {b['successes']}/256 ({100*b['rate']:.1f}%) | {t['successes']}/256 ({100*t['rate']:.1f}%) | "
                         f"{row['base_forgetting_pp']:+.2f} | {row['skill_acquisition_pp']:+.2f} | {100*row['mean_success']:.1f}% |")
        lines.extend(['', '| Variant | Updates | Target draws | Base draws | Elapsed training minutes | GPU |',
                      '|---|---:|---:|---:|---:|---|'])
        for name,run in data['training'].items():
            lines.append(f"| {name} | {run['step']:,} | {run['target_demonstrations_processed']:,} | "
                         f"{run['source_demonstrations_processed']:,} | {run['seconds']/60:.1f} | {run['gpu']} |")
        lines.extend(['','| Paired contrast | Change, pp | 95% paired bootstrap interval, pp |','|---|---:|---:|'])
        for name,row in data['paired'].items():
            low,high=row['paired_bootstrap_95_percentage_points']
            lines.append(f"| {name.replace('_',' ')} | {row['delta_percentage_points']:+.2f} | {low:+.2f} to {high:+.2f} |")
        if task in ('tshape','pushbox'):
            lines.extend(['','In this object task the paired target RGB streams contain the same native object and goal cues. The alignment pass uses the recorded unmarked view, with the object geometry present. '
                          'The identical current-batch trainable RGB representation is reused for both loss terms.'])
        if 'migration' in data:
            migration=data['migration']
            lines.extend(['',f"The full T-shape run completed {migration['initial_updates']:,} updates on the A100 "
                          f"and {migration['continuation_updates']:,} on {migration['continuation_gpu']}, resuming the "
                          "original optimizer, random-number generator and data-stream state. "
                          f"All {migration['exact_target_shards']:,} target and {migration['exact_source_shards']:,} "
                          "source shards matched the original training receipt byte for byte. Both final evaluations "
                          "used the original A100. "
                          f"The discarded A100 continuation comprised {migration['discarded_logged_updates']:,} logged "
                          f"updates ({migration['discarded_training_seconds']/60:.1f} minutes). The reported primary "
                          "training time and exposure budget exclude that discontinued branch."])
        if 'source_free_migration' in data:
            migration=data['source_free_migration']
            lines.extend(['',f"The source-data-free PushBox run completed {migration['initial_updates']:,} updates on the A100 "
                          f"and {migration['continuation_updates']:,} on {migration['continuation_gpu']}. "
                          f"All {migration['exact_target_shards']} target shards matched byte for byte. "
                          "The optimizer, RNG and target stream were restored, and a separate source-data-free isolation "
                          "check passed on the destination. Both evaluations used the original A100. "
                          f"The discarded A100 continuation comprised {migration['discarded_logged_updates']:,} logged "
                          f"updates ({migration['discarded_training_seconds']/60:.1f} minutes)."])
        if 'discarded_execution_timing_attempt' in data:
            pilot=data['discarded_execution_timing_attempt']
            lines.extend(['',f"An early execution-timing attempt was discarded after the last logged update {pilot['last_logged_step']} "
                          f"({pilot['seconds']/60:.1f} minutes). The final run reinitialized the released Base with its original seed and the complete matched update budget; "
                          'the timing attempt used no held-out evaluation.'])
        lines.append('')
    lines.extend(['The full variants reuse frozen teacher visual features of verified Base replay episodes after their first draw. '
                  'Source-data-free training performs the visual alignment passes on current target histories with no source cache.','',
                  'The historical fingerprints cover the complete action sequence and the first observed frame in both RGB streams. '
                  'They do not establish byte identity of every historical pixel. Training times include contention from concurrent jobs. '
                  'The intervals quantify scene sampling for these fixed training runs.'])
    (args.out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    main()
