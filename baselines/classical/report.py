"""Audit the complete matched study and generate its figures and tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baselines.domain_expansion.model import sha256
from visual_cube.evaluate import interval
from waypoint_ablations.report import paired
from .inputs import configuration, CONFIG_DIR

TASKS=[('cube','waypoint'),('cube','keepout'),('cube','tshape'),('cube','pushbox'),
       ('tworoom','keepout'),('tworoom','waypoint')]
METHODS=['Original Base','Scratch','Fine-tuning','Full Domain Expansion','Source-data-free Domain Expansion','Our adapter']


def read(p):
    return json.loads(p.read_text())


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def records(path):
    data=read(path)
    return data if isinstance(data,list) else data['results']


def verify_panel(root,domain,task,rows):
    if domain=='cube':
        panel=read(root/'inputs/cube_test_protocol.json')['cases'][task]
        seeds=panel['reset_seeds']
    else:
        panel=read(root/'inputs/tworoom_confirmation.json')['splits']['heldout'][task]
        seeds=[case['reset_seed'] for case in panel['cases']]
        assert [bool(row['cross_room']) for row in rows]==[case['cross_room'] for case in panel['cases']]
    assert len(rows)==256 and [row['reset_seed'] for row in rows]==seeds
    for i,row in enumerate(rows):
        if domain=='cube' and task in ('tshape','pushbox'):
            rng=np.random.default_rng(np.random.SeedSequence([seeds[i],panel['latent_seed'],0,0x4F424A45]))
        else:
            rng=np.random.default_rng(np.random.SeedSequence([panel['latent_seed'],i,0,1616]))
        z=rng.standard_normal((2,16)).astype(np.float32)
        np.testing.assert_array_equal(np.asarray(row['base_z'],np.float32),z[0])
        private=row.get('skill_z',row.get('private_z'))
        if isinstance(private,list) and len(private)==16:
            np.testing.assert_array_equal(np.asarray(private,np.float32),z[1])
    return rows


def rate(rows):
    yes=sum(bool(r['success']) for r in rows)
    low,high=interval(yes,len(rows))
    result=dict(successes=yes,trials=len(rows),success_pct=yes/len(rows)*100,
                wilson_low_pct=low*100,wilson_high_pct=high*100)
    if rows and 'strict' in rows[0]:
        result.update(strict_successes=sum(bool(r['strict']) for r in rows),
                      same_room_successes=sum(bool(r['success']) for r in rows if not r['cross_room']),
                      cross_room_successes=sum(bool(r['success']) for r in rows if r['cross_room']))
    return result


def comparison(a,b):
    return paired([int(r['success']) for r in a],[int(r['success']) for r in b])


def archived_reference(root,domain,task,name):
    path=root/'comparators'/domain/task/f'{name}.json'
    meta=read(root/'comparators/manifest.json')[f'{domain}/{task}'][name]
    assert sha256(path)==meta['sha256']
    target='base' if name in ('original_base','full_base','sdf_base') else task
    data=verify_panel(root,domain,target,records(path))
    assert rate(data)['successes']==meta['successes']
    return data


def fresh_reference(root,domain,task,gpu,name):
    label='base' if name=='base' else f'{task}_{name}'
    ref=root/'references'/f'colab{gpu}'/domain
    path=ref/label/'records.json' if domain=='cube' else ref/f'{label}.json'
    if not path.exists():
        raise FileNotFoundError(f'Current GPU reference is not archived: {path}')
    assert (ref/'runtime.json').is_file()
    if name.startswith(('full_','sdf_')):
        cfg=configuration(domain,task)
        variant='full' if name.startswith('full_') else 'source-data-free'
        panel=name.rsplit('_',1)[1]
        model=f'models/domain_expansion/{domain}-{task}-{variant}.pt'
        asset=next(r for r in read(CONFIG_DIR/'assets.json')['assets'] if r['path']==model)
        evidence=read(path.parent/'provenance.json') if domain=='cube' else read(path)
        assert evidence['checkpoint_sha256']==asset['sha256']
        assert evidence['protocol_sha256']==cfg['protocol_sha256'] and evidence['role']==f'expanded-{panel}'
    return verify_panel(root,domain,'base' if name in ('base','full_base','sdf_base') else task,records(path))


def audit_run(root,job,published_models=None):
    name=job['name'];path=root/'runs'/name
    cfg=configuration(job['domain'],job['task'])
    meta=read(path/'primary/config.json');done=read(path/'primary/DONE.json')
    proof=read(path/'checkpoint_verified.json');archive=read(path/'ARCHIVED.json')
    assert all((proof['verified'],archive['verified'],done['complete']))
    assert meta['mode']==job['mode'] and meta['skill']==job['task'] and meta['domain']==job['domain']
    assert meta['steps']==done['step']==proof['step']==cfg['steps']==job['steps']
    assert (meta['episodes'],meta['batch'],meta['seed'],meta['lr'])==(cfg['target_demonstrations'],cfg['batch'],cfg['seed'],cfg['lr'])
    assert meta['source_replay'] is False and meta['teacher_model'] is False and meta['observation_stream']=='own_images'
    assert meta['pretrained_base_sha256']==(cfg['base_sha256'] if job['mode']=='finetune' else None)
    assert meta['parameter_counts']==proof['counts'] and all(done['all_components_changed'].values())
    if published_models is None:
        assert sha256(path/'primary'/f"step_{job['steps']:06d}.pt")==proof['checkpoint_sha256']
    else:
        model=published_models/f"{job['domain']}-{job['task']}-{job['mode']}.pt"
        assert sha256(model)==proof['checkpoint_sha256']
    for fn,key in (('latest.pt','optimizer_sha256'),('deployment.pt','deployment_sha256')):
        artifact=path/'primary'/fn
        if published_models is None or artifact.exists():
            assert sha256(artifact)==proof[key]
    receipt=root/'receipts'/f"colab{job['gpu']}"/job['domain']/f"{job['task']}.json"
    assert sha256(receipt)==meta['receipt_sha256']
    receipt=read(receipt)
    assert receipt['target']['demonstrations']==cfg['target_demonstrations'] and 'source' not in receipt
    observed={}
    for task in ('base',job['task']):
        folder=path/'eval'/task;record=read(folder/'CLASSICAL_EVAL.json')
        assert record['complete'] and record['checkpoint_sha256']==proof['checkpoint_sha256']
        assert record['protocol_sha256']==cfg['protocol_sha256'] and record['trials']==256
        rows=verify_panel(root,job['domain'],task,records(folder/'records.json'))
        assert rate(rows)['successes']==record['successes']
        observed[task]=rows
    logs={row['step']:row for row in map(json.loads,(path/'primary/train.jsonl').read_text().splitlines())}
    assert sorted(logs)==list(range(25,cfg['steps']+1,25))
    assert all(np.isfinite(row[k]) for row in logs.values() for k in ('loss','rec','latent','kl','adv','D'))
    return dict(job=job,meta=meta,done=done,proof=proof,receipt=receipt,rows=observed,logs=logs)


def report(root,out,partial=False,published_models=None):
    state=read(root/'manager_state.json')
    if not partial:
        assert read(root/'STUDY_DONE.json')['complete']
        assert len(state['jobs'])==12 and all(j['state']=='archived' for j in state['jobs'])
    params=read(root/'comparators/reference_parameters.json')
    all_runs={j['name']:audit_run(root,j,published_models) for j in state['jobs'] if j['state']=='archived'}
    tables=[];contrasts=[];efficiency=[];per_case=[];matches=[];historical=[]
    for domain,task in TASKS:
        label=f'{domain}/{task}';cfg=configuration(domain,task)
        original_base=archived_reference(root,domain,task,'original_base')
        unadapted=archived_reference(root,domain,task,'unadapted')
        adapter=archived_reference(root,domain,task,'adapter')
        references={'Original Base':(original_base,unadapted),
            'Full Domain Expansion':(archived_reference(root,domain,task,'full_base'),archived_reference(root,domain,task,'full_skill')),
            'Source-data-free Domain Expansion':(archived_reference(root,domain,task,'sdf_base'),archived_reference(root,domain,task,'sdf_skill')),
            'Our adapter':(original_base,adapter)}
        for method,(base,skill) in references.items():
            historical.append(dict(domain=domain,task=task,method=method,base=rate(base),skill=rate(skill)))
        fine=all_runs.get(label+'/finetune');scratch=all_runs.get(label+'/scratch')
        primary=fine or scratch
        if primary:
            gpu=primary['job']['gpu']
            try:
                current_base=fresh_reference(root,domain,task,gpu,'base')
                references.update({
                    'Original Base':(current_base,fresh_reference(root,domain,task,gpu,'unadapted')),
                    'Our adapter':(current_base,fresh_reference(root,domain,task,gpu,'adapter')),
                    'Full Domain Expansion':(fresh_reference(root,domain,task,gpu,'full_base'),fresh_reference(root,domain,task,gpu,'full_skill')),
                    'Source-data-free Domain Expansion':(fresh_reference(root,domain,task,gpu,'sdf_base'),fresh_reference(root,domain,task,gpu,'sdf_skill'))})
            except FileNotFoundError:
                if not partial:raise
        if fine and scratch:
            assert fine['receipt']['target']['shards']==scratch['receipt']['target']['shards']
            assert fine['meta']['parameter_counts']==scratch['meta']['parameter_counts'] and fine['meta']['recipe']==scratch['meta']['recipe']
        for mode,run in [('finetune',fine),('scratch',scratch)]:
            if not run:continue
            method='Fine-tuning' if mode=='finetune' else 'Scratch'
            base,skill=run['rows']['base'],run['rows'][task];gpu=run['job']['gpu']
            try:
                current_base=fresh_reference(root,domain,task,gpu,'base')
                current_adapter=fresh_reference(root,domain,task,gpu,'adapter')
                current_unadapted=fresh_reference(root,domain,task,gpu,'unadapted')
            except FileNotFoundError:
                if not partial:raise
                current_base,current_adapter,current_unadapted=original_base,adapter,unadapted
            references[method]=(base,skill)
            if mode=='finetune':
                contrasts.append(dict(domain=domain,task=task,contrast='Forgetting (current Base − fine-tuned Base)',**comparison(current_base,base)))
            contrasts.append(dict(domain=domain,task=task,contrast=f'Adapter gain over {mode}',**comparison(current_adapter,skill)))
            matches.append(dict(domain=domain,task=task,mode=mode,gpu=gpu,
                current_base=rate(current_base),current_unadapted=rate(current_unadapted),current_adapter=rate(current_adapter),
                current_policy_base=rate(base),current_policy_skill=rate(skill),
                prior_shard_match=run['meta']['prior_domain_expansion_shard_match']))
            count=run['proof']['counts'];done=run['done']
            latency_path=root/'runs'/run['job']['name']/'latency.json'
            latency=read(latency_path) if latency_path.exists() else {}
            if latency:assert latency['checkpoint_sha256']==run['proof']['checkpoint_sha256']
            efficiency.append(dict(domain=domain,task=task,mode=mode,gpu=done['gpu'],updates=cfg['steps'],
                target_draws=cfg['steps']*cfg['batch'],**count,seconds=done['seconds'],peak_bytes=done['peak_allocated_bytes'],
                inference_only_bytes=done['inference_only_bytes'],checkpoint_bytes=done['checkpoint_bytes'],
                optimizer_checkpoint_bytes=done['optimizer_checkpoint_bytes'],
                inference_latency_mean_ms=latency.get('mean_ms'),inference_latency_p50_ms=latency.get('p50_ms'),
                inference_latency_p95_ms=latency.get('p95_ms'),
                adapter_additional_inference=params[domain]['skills'][task]['additional_inference'],
                adapter_additional_tensor_bytes=params[domain]['skills'][task]['additional_inference_tensor_bytes']))
        if fine and scratch:
            contrasts.append(dict(domain=domain,task=task,contrast='Transfer gain (fine-tuned − scratch target)',
                **comparison(fine['rows'][task],scratch['rows'][task])))
        for method,(base,skill) in references.items():
            b,t=rate(base),rate(skill)
            tables.append(dict(domain=domain,task=task,method=method,demonstrations=cfg['target_demonstrations'],updates=cfg['steps'],
                **{f'base_{key}':v for key,v in b.items()},**{f'skill_{key}':v for key,v in t.items()}))
            for panel,rows in [('base',base),('skill',skill)]:
                per_case.extend(dict(domain=domain,task=task,method=method,panel=panel,reset_seed=r['reset_seed'],
                    success=int(r['success']),**{k:r[k] for k in ('strict','cross_room') if k in r}) for r in rows)
    out.mkdir(parents=True,exist_ok=True)
    for path,rows in [('comparison.csv',tables),('contrasts.csv',contrasts),('efficiency.csv',efficiency),('per_case.csv',per_case)]:
        write_csv(out/path,rows)
    data=dict(complete=not partial,run_count=len(all_runs),results=tables,contrasts=contrasts,efficiency=efficiency,
              current_gpu_references=matches,prior_comparator_results=historical,parameter_reference=params)
    (out/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    markdown(out,data)
    if len(all_runs)==12: figures(out,data,all_runs)
    print('Audited',len(all_runs),'classical runs and all prior comparator cases',flush=True)


def markdown(out,data):
    rows=data['results']
    lines=['# Classical full-policy baselines','',
        'Both classical modes use the original published Base BicycleGAN recipe, the same target corpus per skill, released seed, batch eight and final update budget. Fine-tuning initializes the complete released Base including its training posterior and discriminator. Scratch uses the original random initialization and deterministic visual widening. Adam and schedule/RNG state start fresh. Both use the marked target RGB history, native style modulation and 16D latent, with no additional architecture or preservation losses. EMA visual and generator weights are evaluated at the fixed budget.','',
        '## Fixed-panel results','',
        'The reference columns use current-hardware re-evaluations on the fine-tuning GPU for each skill (or the scratch GPU if that is the only completed run). Prior reference scores remain available in results.json. Each cell reports Base / target success. Forgetting and adapter-gain contrasts use the corresponding classical run’s GPU. Scratch Base performance is a generalization diagnostic.','',
        '| Domain and skill | Original Base | Scratch | Fine-tuning | Full Domain Expansion | Source-data-free Domain Expansion | Our adapter |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d,t in TASKS:
        by={r['method']:r for r in rows if r['domain']==d and r['task']==t}
        def cell(m):
            if m not in by:return 'Pending'
            r=by[m]
            return f"{r['base_successes']}/256 ({r['base_success_pct']:.1f}%) / {r['skill_successes']}/256 ({r['skill_success_pct']:.1f}%)"
        lines.append('| '+('TwoRoom' if d=='tworoom' else 'Cube')+' '+t+' | '+' | '.join(cell(m) for m in METHODS)+' |')
    lines+=['','## TwoRoom strict and room-specific success','','| Skill | Method | Base strict /256 | Skill strict /256 | Skill same room /128 | Skill cross room /128 |','|---|---|---:|---:|---:|---:|']
    for r in rows:
        if r['domain']=='tworoom':
            lines.append(f"| {r['task']} | {r['method']} | {r['base_strict_successes']} | {r['skill_strict_successes']} | {r['skill_same_room_successes']} | {r['skill_cross_room_successes']} |")
    lines+=['','## Matched effects','','| Skill | Contrast | Change (pp) | 95% paired bootstrap interval (pp) |','|---|---|---:|---:|']
    for r in data['contrasts']:
        a,b=r['ci95_pp'];lines.append(f"| {r['domain']} {r['task']} | {r['contrast']} | {r['change_pp']:+.2f} | {a:+.2f} to {b:+.2f} |")
    lines+=['','The comparison CSV contains Wilson 95% intervals and TwoRoom strict, same-room and cross-room success counts. Per-case results are in per_case.csv. Paired intervals use 20,000 resamples of matched reset cases.','',
        '## Training and deployment resources','','| Skill | Mode | GPU | Updates | Minutes | Peak allocated GiB | Full trainable | Deployed | Inference checkpoint MiB |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in data['efficiency']:
        lines.append(f"| {r['domain']} {r['task']} | {r['mode']} | {r['gpu']} | {r['updates']:,} | {r['seconds']/60:.1f} | {r['peak_bytes']/2**30:.2f} | {r['trainable']:,} | {r['deployed_inference']:,} | {r['inference_only_bytes']/2**20:.2f} |")
    lines+=['','Full fine-tuning can overwrite the Base with no added persistent parameters. Retaining Base and each skill through independent checkpoints requires one full deployed policy per skill in both classical modes. Adapters share the Base and retain only additional inference tensors. The efficiency CSV records serialized storage, measured inference latency and training hardware. Inference latency was measured during the experiments on the listed devices, with possible concurrent GPU load.','',
        '| Domain | Retained skills | Added independent-policy parameters | Added adapter parameters | Reduction in added parameters |',
        '|---|---:|---:|---:|---:|']
    for domain,reference in data['parameter_reference'].items():
        count=len(reference['skills'])
        independent=count*reference['base']['deployed_inference']
        adapter=sum(skill['additional_inference'] for skill in reference['skills'].values())
        reduction=100*(1-adapter/independent)
        label='TwoRoom' if domain=='tworoom' else 'Cube'
        lines.append(f'| {label} | {count} | {independent:,} | {adapter:,} | {reduction:.1f}% |')
    lines+=['','## Dataset and renderer audit','']
    for r in data['current_gpu_references']:
        a=r['prior_shard_match']
        lines.append(f"- {r['domain']} {r['task']} {r['mode']} (Colab {r['gpu']}) used {a['matched']}/{a['total']} byte-identical prior Domain Expansion shards. The current Base reference reached {r['current_base']['successes']}/256 and current released adapter reached {r['current_adapter']['successes']}/256.")
    waypoint_rows=[r for r in data['current_gpu_references'] if r['domain']=='tworoom' and r['task']=='waypoint']
    if waypoint_rows and any(not r['prior_shard_match']['exact'] for r in waypoint_rows):
        lines+=['','The TwoRoom Waypoint corpus was reconstructed with the released data generators and original teacher. Its 128 scripted shards matched the historic corpus byte for byte. The remaining 128 policy-teacher shards retained the original episode indices, action counts and rejection counts, but their historical HDF5 hashes could not be reproduced across hardware and dependency probes. Both classical modes used the same fixed reconstructed corpus, and the exact newly generated teacher bytes were preserved losslessly. The corresponding historical Domain Expansion and adapter comparisons therefore have a documented data-reconstruction limitation.']
    if data['complete']:
        lines+=['','## Scientific findings','']
        transfers=[r for r in data['contrasts'] if r['contrast'].startswith('Transfer gain')]
        forgetting=[r for r in data['contrasts'] if r['contrast'].startswith('Forgetting')]
        for name,group in [('Transfer gain',transfers),('Forgetting',forgetting)]:
            largest=max(group,key=lambda r:r['change_pp']);smallest=min(group,key=lambda r:r['change_pp'])
            lines.append(f"{name} ranged from {smallest['change_pp']:+.1f} pp ({smallest['domain']} {smallest['task']}) to {largest['change_pp']:+.1f} pp ({largest['domain']} {largest['task']}).")
        negative=[f"{r['domain']} {r['task']}" for r in transfers if r['change_pp']<0]
        lines.append(f"Fine-tuning had higher target success on {sum(r['change_pp']>0 for r in transfers)}/{len(transfers)} skills. Negative observed transfer: {', '.join(negative) if negative else 'none'}.")
        for mode in ('finetune','scratch'):
            gains=[r for r in data['contrasts'] if r['contrast']==f'Adapter gain over {mode}']
            lines.append(f"The adapter had higher success on {sum(r['change_pp']>0 for r in gains)}/{len(gains)} matched {mode} comparisons, with mean change {np.mean([r['change_pp'] for r in gains]):+.1f} pp.")
        different_hardware=[]
        for domain,task in TASKS:
            pair=[r for r in data['current_gpu_references'] if r['domain']==domain and r['task']==task]
            if len({r['gpu'] for r in pair})>1:
                different_hardware.append(f'{domain} {task}')
        if different_hardware:
            lines.append(f"The fine-tuning and scratch runs for {', '.join(different_hardware)} used different GPU models. Their transfer contrast uses matched case seeds and target data, and hardware-dependent numerical and rendering differences may contribute. The per-run reference comparisons use the same evaluation hardware as each classical policy.")
        lines+=['','The conclusions concern six particular skills and one training seed per skill. Scene-level intervals measure evaluation uncertainty, and training-seed variability is unmeasured. Differences in renderer execution and exact corpus reconstruction are disclosed above.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')


def figures(out,data,all_runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#8b959d','#b65c55','#276d91','#667c52','#d29a52','#654e91']
    domain_names={'cube':'Cube','tworoom':'TwoRoom'}
    task_names={'waypoint':'Waypoint','keepout':'Keepout','tshape':'T-shape','pushbox':'PushBox'}
    labels=[f'{domain_names[d]}\n{task_names[t]}' for d,t in TASKS];x=np.arange(len(TASKS));rows=data['results']
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
        plt.close(fig)
    for panel,filename in [('skill','skill_acquisition'),('base','base_retention')]:
        fig,ax=plt.subplots(figsize=(12,5),layout='constrained');width=.125
        for i,method in enumerate(METHODS):
            vals=[next(r[f'{panel}_success_pct'] for r in rows if r['domain']==d and r['task']==t and r['method']==method) for d,t in TASKS]
            ax.bar(x+(i-2.5)*width,vals,width,label=method,color=colors[i])
        ax.set_xticks(x,labels);ax.set_ylim(0,108);ax.set_ylabel('Held-out success (%)')
        ax.grid(axis='y',alpha=.2);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.16),frameon=False)
        save(fig,filename)
    for prefix,filename,ylabel in [('Transfer gain','transfer_gain','Fine-tuned − scratch success (pp)'),
                                  ('Forgetting','catastrophic_forgetting','Original Base − fine-tuned Base (pp)')]:
        fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
        group=[next(r for r in data['contrasts'] if r['domain']==d and r['task']==t and r['contrast'].startswith(prefix)) for d,t in TASKS]
        delta=np.array([r['change_pp'] for r in group]);ci=np.array([r['ci95_pp'] for r in group])
        ax.bar(x,delta,color=np.where(delta>=0,'#276d91','#b65c55'))
        ax.errorbar(x,delta,yerr=np.stack((delta-ci[:,0],ci[:,1]-delta)),fmt='none',color='#333333',capsize=4)
        ax.axhline(0,color='#333333',lw=.8);ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2)
        save(fig,filename)
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    independent=[data['parameter_reference'][d]['base']['deployed_inference']/1e6 for d,t in TASKS]
    adapter=[data['parameter_reference'][d]['skills'][t]['additional_inference']/1e6 for d,t in TASKS]
    ax.bar(x-.19,independent,.38,label='Complete independent policy',color='#276d91')
    ax.bar(x+.19,adapter,.38,label='Shared Base + adapter',color='#654e91')
    ax.set_xticks(x,labels);ax.set_ylabel('Extra inference parameters (millions)');ax.legend(frameon=False)
    save(fig,'additional_inference_parameters')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,domain in zip(axes,('cube','tworoom')):
        p=data['parameter_reference'][domain];base=p['base_inference_tensor_bytes']/2**20
        skills=[t for d,t in TASKS if d==domain];n=np.arange(len(skills)+1)
        for mode,color,style,title in [('finetune','#276d91','-','Fine-tuning'),('scratch','#b65c55','--','Scratch')]:
            sizes=[next(r['inference_only_bytes'] for r in data['efficiency'] if r['domain']==domain and r['task']==t and r['mode']==mode)/2**20 for t in skills]
            ax.plot(n,base+np.r_[0,np.cumsum(sizes)],marker='o',linestyle=style,label=title,color=color,
                    markerfacecolor='none' if mode=='scratch' else color)
        sizes=[p['skills'][t]['additional_inference_tensor_bytes']/2**20 for t in skills]
        ax.plot(n,base+np.r_[0,np.cumsum(sizes)],'o-',color='#654e91',label='Shared Base + adapters')
        ax.set(title=domain_names[domain],xlabel='Number of retained skills',ylabel='Serialized inference storage (MiB)',xticks=n)
        ax.legend(frameon=False);ax.grid(alpha=.2)
    save(fig,'cumulative_storage')
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,(d,t) in zip(axes.flat,TASKS):
        for mode,color,title in [('finetune','#276d91','Fine-tuning'),('scratch','#b65c55','Scratch')]:
            log=all_runs[f'{d}/{t}/{mode}']['logs'];steps=np.array(sorted(log));val=np.array([log[s]['rec'] for s in steps])
            window=min(20,len(val))
            ax.plot(steps[window-1:],np.convolve(val,np.ones(window)/window,mode='valid'),label=title,color=color)
        ax.set(title=f'{domain_names[d]} {task_names[t]}',xlabel='Optimizer update',ylabel='Action reconstruction')
        ax.grid(alpha=.2);ax.legend(frameon=False)
    save(fig,'training_convergence')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--published-models',type=Path,
                   help='Verify released evaluated checkpoints and use archived optimizer/deployment audit receipts')
    args=p.parse_args()
    report(args.archive,args.out,args.partial,args.published_models)


if __name__=='__main__':
    main()
