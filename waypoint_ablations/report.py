"""Audit the frozen Waypoint comparison and produce publication-ready tables and figures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import math

import numpy as np

from rgb_cube.benchmark import cases
from .verify_inputs import PLAN
from visual_cube.evaluate import interval
from visual_cube.recipes import recipe_for


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def paired(a,b,seed=20261219):
    delta=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    rng=np.random.default_rng(seed)
    samples=delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(axis=1)*100
    return dict(change_pp=float(delta.mean()*100),ci95_pp=np.quantile(samples,[.025,.975]).tolist(),
                improved=int((delta>0).sum()),degraded=int((delta<0).sum()))


def local_study(plan, primary_only):
    """Enumerate the published protocol for runs produced on a local machine."""
    def job(variant, seed=44, name=None, reference=False):
        return dict(name=name or f'seed{seed}/{variant}', variant=variant, seed=seed,
                    gpu=None, reuse=reference)

    jobs=[job('rank_32', reference=True)]
    jobs.extend(job(variant) for variant in plan['primary_queue'])
    if not primary_only:
        jobs.append(job('rank_32', name='seed44/rank_32_reproduction'))
        jobs.extend(job(variant, seed) for seed in plan['extra_seeds']
                    for variant in ('rank_32','rank_0','input_conditioning','deterministic'))
    return dict(complete=not primary_only, jobs=jobs,
                extra_decision=dict(run_extra_seeds=not primary_only, pending=primary_only))


def audit(root, primary_only=False, receipt=None):
    plan=read(PLAN)
    if receipt is not None:
        state=local_study(plan, primary_only)
        receipt_paths={None:receipt}
    elif primary_only:
        state=read(root/'manager_state.json')
        state['jobs']=[j for j in state['jobs'] if j['seed']==44 and not j['optional']]
        assert len(state['jobs'])==9 and all(j['state']=='archived' for j in state['jobs'])
        state['extra_decision']=dict(run_extra_seeds=False, pending=True)
    else:
        state=read(root/'STUDY_DONE.json')
        assert state['complete']
    if receipt is None:
        receipt_paths={i:root/f'input_receipt_colab{i}.json' for i in (3,4)}
    receipts=[read(path) for path in receipt_paths.values()]
    assert all(r['complete'] for r in receipts)
    assert all(r['target']==receipts[0]['target'] for r in receipts), 'Training corpora differ'
    target=receipts[0]['target']
    assert target['demonstrations']==1021 and target['shard_count']==451 and target['exact_original_hdf5']
    assert all(r['config']==plan and not r['source_replay'] for r in receipts)
    panel=cases()['cases']['waypoint']
    seeds=panel['reset_seeds']
    draws=[np.random.default_rng(np.random.SeedSequence([panel['latent_seed'],i,0,1616]))
           .standard_normal((2,16)).astype(np.float32).tolist() for i in range(256)]
    results=[]
    for job in state['jobs']:
        path=root/'runs'/job['name']
        meta=read(path/'experiment.json')
        assert meta['base_sha256']==plan['base_sha256'] and meta['protocol_sha256']==plan['protocol_sha256']
        assert meta['batch']==8 and meta['selected_updates']==3000 and meta['seed']==job['seed']
        assert meta['input_receipt_sha256']==sha256(receipt_paths[job['gpu']])
        verified=read(path/'checkpoint_verified.json')
        assert verified['verified'] and verified['base_gate_zero_bitwise_equal'] and verified['step']==3000
        assert verified['rank']==meta['rank'] and verified['mode']==meta['mode']
        assert verified['frozen_reference']==receipts[0]['frozen_reference']
        if job['variant']=='deterministic':
            assert verified['deterministic_invariance']
        configuration=read(path/'primary/config.json')
        training_args=configuration['args']
        assert training_args['seed']==job['seed'] and training_args['batch']==8
        assert training_args['lr']==plan['lr'] and training_args['warmup']==plan['warmup']
        assert training_args['cache_frozen_visual'] and training_args['replace_base_latent']
        assert configuration['episodes']==1021 and configuration['source_recipe']=='waypoint'
        assert configuration['frozen_reference']==receipts[0]['frozen_reference']
        assert configuration['pixel_inputs_only'] and not configuration['teacher_code_fields_read']
        assert configuration['selection_weights']=='raw skill'
        adapter=configuration['adapter_config']
        for key in ('style_dim','context_hidden','modulation_rank','output_rank','new_z_dim','context_dim','replace_base_latent'):
            assert adapter[key]==plan['architecture'][key]
        assert adapter['rank']==meta['rank'] and adapter['output_modulation']==(meta['mode']!='input_conditioning')
        assert not training_args.get('skill_grid') and not training_args.get('feedback')
        original_recipe={key:value for key,value in recipe_for('waypoint','published').dictionary().items()
                         if key not in ('known','label','counterfactual')}
        if meta['mode']=='deterministic':original_recipe.update(latent=0.,kl=0.)
        assert configuration['retained_loss_recipe']==original_recipe
        if not job['reuse']:assert training_args['steps']==plan['steps']
        checkpoint=path/'primary/step_003000.pt'
        digest=sha256(checkpoint)
        assert digest==verified['checkpoint_sha256']==read(path/'DONE.json')['final_checkpoint_sha256']
        if job['reuse']:
            assert digest==plan['released_skill_sha256']
        if not job['reuse']:
            assert (path/'primary/latest.pt').is_file()
            audit_rows=[json.loads(line) for line in (path/'primary/gradient_audit.jsonl').read_text().splitlines()]
            assert all(value is not None and math.isfinite(value)
                       for row in audit_rows for value in row['gradients'].values())
            assert any(row['step']==501 for row in audit_rows), 'Adversarial update was not checked'
        if receipt is None:
            assert read(path/'ARCHIVED.json')['final_checkpoint_sha256']==digest
        records=read(path/'eval/records.json')
        summary=read(path/'eval/summary.json')
        assert len(records)==256 and summary['full_frozen_split']
        assert [row['reset_seed'] for row in records]==seeds
        for row,code in zip(records,draws):
            assert row['code_index']==0 and row['base_z']==code[0] and row['skill_z']==code[1]
        outcomes=[int(row['success']) for row in records];success=sum(outcomes)
        assert summary['successes']==success and summary['trials']==256
        logs=[json.loads(x) for x in (path/'primary/train.jsonl').read_text().splitlines()]
        last={row['step']:row for row in logs if row['step']<=3000}
        assert sorted(last)==list(range(25,3001,25))
        assert all(math.isfinite(row[k]) for row in last.values() for k in ('loss','rec','latent','kl','adv','D','preservation'))
        if job['variant']=='deterministic':
            assert all(row['latent']==0. and row['kl']==0. for row in last.values())
        done=read(path/'primary/DONE.json')
        assert done['complete'] and done['step']==3000
        counts=verified['parameters']
        results.append(dict(name=job['name'],variant=job['variant'],seed=job['seed'],gpu=job['gpu'],
                            reference=job['reuse'],rank=meta['rank'],mode=meta['mode'],successes=success,
                            trials=256,success_rate=success/256.,wilson95=interval(success,256),
                            paired_outcomes=outcomes,parameters=counts,checkpoint_sha256=digest,
                            checkpoint_bytes=verified['checkpoint_bytes'],
                            training_seconds=done['seconds'],peak_memory_bytes=done.get('peak_allocated_bytes'),
                            duplicate_training_log_rows=len(logs)-len(last),base_preserved=True))
    primary=[r for r in results if r['seed']==44 and r['name']!='seed44/rank_32_reproduction']
    assert {r['variant'] for r in primary}=={'rank_0','rank_1','rank_4','rank_8','rank_16','rank_32','rank_64','input_conditioning','deterministic'}
    assert len(primary)==9
    reference=next(r for r in primary if r['variant']=='rank_32')
    assert reference['reference']
    for r in results:
        match=next(x for x in results if x['seed']==r['seed'] and x['variant']=='rank_32'
                   and x['name']!='seed44/rank_32_reproduction')
        r['paired_vs_full']=paired(r['paired_outcomes'],match['paired_outcomes'])
    if state['extra_decision']['run_extra_seeds']:
        for seed in (45,46):
            assert {r['variant'] for r in results if r['seed']==seed}=={'rank_32','rank_0','input_conditioning','deterministic'}
    return results,primary,state


def make_figures(root,out,primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':160})
    variants={r['variant']:r for r in primary}
    ranks=sorted((r for r in primary if r['mode']=='rank'),key=lambda r:r['rank'])
    colors=plt.cm.viridis(np.linspace(.12,.9,len(ranks)))
    labels={'rank_32':'Full (r=32)','rank_0':'Modulation only (r=0)','rank_1':'Rank 1',
            'rank_4':'Rank 4','rank_8':'Rank 8','rank_16':'Rank 16','rank_64':'Rank 64',
            'input_conditioning':'Input-conditioned LoRA','deterministic':'Deterministic'}
    def ci(r):
        return [(r['success_rate']-r['wilson95'][0])*100,(r['wilson95'][1]-r['success_rate'])*100]
    def save(fig,name):
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.3,3.8),layout='constrained')
    x=np.arange(len(ranks));y=np.array([r['success_rate']*100 for r in ranks])
    ax.errorbar(x,y,yerr=np.array([ci(r) for r in ranks]).T,fmt='o-',color='#156a83',capsize=4,lw=1.6)
    ax.scatter(x[5],y[5],s=85,marker='D',c='#da7843',edgecolor='white',zorder=4,label='Released full policy')
    ax.set_xticks(x,[str(r['rank']) for r in ranks]);ax.set_ylim(0,105)
    ax.set_xlabel('LoRA rank (conditional modulation fixed)');ax.set_ylabel('Waypoint success (%)')
    ax.grid(axis='y',alpha=.2);ax.legend(loc='lower right',frameon=False)
    save(fig,'success_vs_rank')
    fig,ax=plt.subplots(figsize=(7.0,4.3),layout='constrained')
    for i,r in enumerate(ranks):
        point=(r['parameters']['additional_inference']/1e6,r['success_rate']*100)
        ax.errorbar(*point,yerr=np.array(ci(r))[:,None],fmt='D' if r['rank']==32 else 'o',
                    color=colors[i],capsize=3,markersize=6)
        ax.annotate(f"r={r['rank']}",point,xytext=(4,5),textcoords='offset points',fontsize=8)
    for key,marker,color in [('input_conditioning','s','#ba5171'),('deterministic','^','#d58a24')]:
        r=variants[key]
        ax.errorbar(r['parameters']['additional_inference']/1e6,r['success_rate']*100,
                    yerr=np.array(ci(r))[:,None],fmt=marker,color=color,capsize=3,
                    markersize=7,label=labels[key])
    ax.set(xlabel='Additional deployed parameters (millions)',ylabel='Waypoint success (%)',ylim=(0,105))
    ax.grid(axis='y',alpha=.2);ax.legend(loc='lower right',frameon=False,fontsize=8)
    save(fig,'success_vs_inference_parameters')
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.8),layout='constrained')
    for r,color in zip(ranks,colors):
        logs=[json.loads(x) for x in (root/'runs'/r['name']/'primary/train.jsonl').read_text().splitlines()]
        rows=sorted({x['step']:x for x in logs if x['step']<=3000}.values(),key=lambda x:x['step'])
        steps=np.array([x['step'] for x in rows])
        for ax,field in zip(axes,('rec','loss')):
            values=np.array([x[field] for x in rows])
            smooth=np.convolve(values,np.ones(5)/5,mode='valid')
            ax.plot(steps[4:],smooth,color=color,label=f"r={r['rank']}",lw=1.2,
                    linestyle='--' if r['rank']==32 else '-')
    for ax,ylabel in zip(axes,('Reconstruction loss','Total training objective')):
        ax.set(xlabel='Optimizer update',ylabel=ylabel);ax.grid(alpha=.2)
    axes[1].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,'training_convergence_ranks')
    order=ranks+[variants['input_conditioning'],variants['deterministic']]
    keys=['skill_visual_encoder','private_mapping','context_network','lora_total','hidden_modulation',
          'output_modulation','input_conditioning_projection']
    names=['Skill RGB encoder','Private mapping','Context network','LoRA','Hidden modulation','Output modulation','Input projection']
    palette=['#527a9a','#78b0bb','#9cabc5','#db9b4b','#905c9f','#c18bc4','#b95566']
    fig,ax=plt.subplots(figsize=(8.1,5.2),layout='constrained')
    cumulative=np.zeros(len(order))
    for k,label,color in zip(keys,names,palette):
        counts=np.array([r['parameters'][k]/1e6 for r in order])
        ax.barh(np.arange(len(order)),counts,left=cumulative,color=color,label=label)
        cumulative+=counts
    ax.set_yticks(np.arange(len(order)),[labels[r['variant']] for r in order])
    ax.invert_yaxis();ax.set_xlabel('Additional deployed parameters (millions)')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.11),ncol=3,fontsize=8)
    save(fig,'parameter_breakdown')
    # The scene indices and representative variant list were fixed in plan.json before training.
    plan=read(PLAN)
    representative=plan['qualitative_variants']
    paths={key:read(root/'runs'/variants[key]['name']/'trajectories.json') for key in representative}
    indices=plan['qualitative_case_indices']
    assert all([r['case_index'] for r in rows]==indices for rows in paths.values())
    fig,axes=plt.subplots(len(indices),len(representative),figsize=(14.2,9.5),layout='constrained')
    norm=Normalize(vmin=0,vmax=.3)
    for i,index in enumerate(indices):
        sample=[paths[key][i] for key in representative]
        for a in sample[1:]:
            for key in ('start','goal','waypoint'):
                np.testing.assert_allclose(a[key],sample[0][key],rtol=0,atol=1e-8)
        combined=np.concatenate([np.asarray(r['path'])[:,:2] for r in sample]+[np.asarray([sample[0]['start'][:2],sample[0]['goal'][:2],sample[0]['waypoint'][:2]])])
        lo=combined.min(0)-.033;hi=combined.max(0)+.033
        for j,(ax,row) in enumerate(zip(axes[i],sample)):
            path=np.asarray(row['path'])
            if len(path)>1:
                segments=np.stack([path[:-1,:2],path[1:,:2]],axis=1)
                lc=LineCollection(segments,cmap='viridis',norm=norm,linewidth=1.4)
                lc.set_array((path[:-1,2]+path[1:,2])/2);ax.add_collection(lc)
            start,goal,w=np.array(row['start']),np.array(row['goal']),np.array(row['waypoint'])
            ax.add_patch(Circle(w[:2],w[3],facecolor='#75bf7a',edgecolor='#36994e',alpha=.25,lw=1.2))
            ax.scatter(*start[:2],marker='o',s=17,c='#333333',zorder=3)
            ax.scatter(*goal[:2],marker='*',s=42,c='#c54b43',zorder=3)
            ax.scatter(*path[-1,:2],marker='x',s=22,c='#333333',zorder=3)
            ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal')
            ax.tick_params(labelsize=7)
            ax.text(.98,.97,'Success' if row['score']['success'] else 'Failure',ha='right',va='top',
                    transform=ax.transAxes,fontsize=8,color='#1d7045' if row['score']['success'] else '#9a3c32')
            if i==0:ax.set_title(labels[representative[j]],fontsize=9)
            if j==0:ax.set_ylabel(f"Case {index} · y (m)",fontsize=8)
            if i==len(indices)-1:ax.set_xlabel('x (m)',fontsize=8)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis'),ax=axes,shrink=.64,label='Cube height (m)')
    save(fig,'matched_trajectories')
    return labels


def report(root,out,primary_only=False,receipt=None):
    out.mkdir(parents=True,exist_ok=True)
    results,primary,state=audit(root,primary_only,receipt)
    labels=make_figures(root,out,primary)
    ordered=sorted(primary,key=lambda r:(r['mode']!='rank',r['rank'],r['variant']))
    def display(r):
        pair=r['paired_vs_full'];lo,hi=np.array(r['wilson95'])*100
        pp=pair['change_pp'];a,b=pair['ci95_pp']
        return f"| {labels[r['variant']]} | {r['successes']}/256 ({100*r['success_rate']:.1f}%) | {lo:.1f}–{hi:.1f} | {pp:+.1f} [{a:+.1f}, {b:+.1f}] | {r['parameters']['additional_inference']:,} |"
    methods=[next(r for r in primary if r['variant']==k) for k in ('rank_32','rank_0','input_conditioning','deterministic')]
    repro=next((r for r in results if r['name']=='seed44/rank_32_reproduction'),None)
    lines=['# Cube Waypoint — matched LoRA and architectural ablations','',
           'All primary runs used the exact released frozen Cube Base and 1,021 original training demonstrations, batch 8, seed 44, and the raw policy at update 3,000. No Base demonstrations or held-out checkpoint selection were used. Each score uses the same 256 held-out resets and latent draws. The reference is the original released rank-32 checkpoint, re-evaluated with the same protocol.','',
           'Wilson intervals quantify evaluation-case uncertainty. Paired differences use 20,000 resamples of matched scenes.','',
           '## Rank sweep and all variants','',
           '| Variant | Waypoint success | Wilson 95% CI (%) | Difference vs full (pp), paired 95% CI | Additional inference parameters |','|---|---:|---:|---:|---:|']
    lines.extend(display(r) for r in ordered)
    lines.extend(['','![Success vs rank](success_vs_rank.png)','','![Success vs deployed parameters](success_vs_inference_parameters.png)','','![Training convergence](training_convergence_ranks.png)','','## Architectural comparison','',
                  '| Variant | Waypoint success | Wilson 95% CI (%) | Difference vs full (pp), paired 95% CI | Additional inference parameters |','|---|---:|---:|---:|---:|'])
    lines.extend(display(r) for r in methods)
    lines.extend(['','## Architecture and parameter accounting','',
        'The released model uses rank-32 LoRA at the generator input, all four hidden blocks and output. Raw LowRank updates are W_up W_down x, without rank-dependent alpha/r scaling. Down matrices use PyTorch Linear initialization and the up matrices start at zero. Conditional modulation rank remains 8 and output modulation rank remains 64 throughout the sweep. The skill encoder, style/context dimensions and frozen native 128D W mapping stay fixed. Input-conditioned LoRA uses a zero-initialized additive projection from 128D context to the 768D initial hidden representation, preserving marked visual and 16D skill-latent access. It removes all additional hidden and output scale/shift modules. Deterministic mode fixes the frozen generator input code to zero, removes the private mapping and posterior encoder, and removes latent inputs from the context network. Its reconstruction, adversarial and neutral-latent preservation terms remain active. KL and latent-cycle terms are zero.','',
        '| Variant | Visual encoder | Private mapping | Context | LoRA | Hidden modulation | Output modulation | Input projection | Extra inference | Posterior encoder | Discriminator | Total trainable |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in ordered:
        c=r['parameters'];keys=['skill_visual_encoder','private_mapping','context_network','lora_total','hidden_modulation','output_modulation','input_conditioning_projection','additional_inference','posterior_encoder','discriminator','all_trainable']
        lines.append('| '+labels[r['variant']]+' | '+' | '.join(f'{c[key]:,}' for key in keys)+' |')
    lines.extend(['','![Parameter breakdown](parameter_breakdown.png)','','## Training resources','',
                  '| Variant | Training minutes | Peak allocated GPU memory (GiB) | Checkpoint size (MiB) | Base fingerprint and gate-off |','|---|---:|---:|---:|---|'])
    for r in ordered:
        peak=r['peak_memory_bytes']
        peak_text=f'{peak/2**30:.2f}' if peak is not None else 'Unavailable in original log'
        if r['reference'] and repro:peak_text=f'{repro["peak_memory_bytes"]/2**30:.2f} (reproduction)'
        lines.append(f"| {labels[r['variant']]} | {r['training_seconds']/60:.1f} | {peak_text} | {r['checkpoint_bytes']/2**20:.2f} | verified, bitwise equal |")
    if repro:
        lines.extend(['',f"The separate same-seed rank-32 reproduction reached {repro['successes']}/256 ({100*repro['success_rate']:.1f}%). Its duration was {repro['training_seconds']/60:.1f} minutes and peak allocated GPU memory {repro['peak_memory_bytes']/2**30:.2f} GiB. It supplies a measured resource comparison; the primary reference remains the released checkpoint."])
    lines.extend(['','## Matched qualitative trajectories','',
                  'Case indices 0, 64, 128, and 192 and the six representative variants were fixed in the experiment plan before training. The plots use cube positions only for reporting; policies see RGB and their allowed latent inputs. Circles mark the waypoint projection, dots mark starts, stars mark goals, and crosses mark final positions.','',
                  '![Matched trajectories](matched_trajectories.png)','','## Scientific interpretation',''])
    full=methods[0]
    rankrows=[r for r in ordered if r['mode']=='rank']
    best=max(rankrows,key=lambda r:r['success_rate'])
    r0=methods[1];inp=methods[2];det=methods[3]
    r16=next(r for r in rankrows if r['rank']==16)
    r64=next(r for r in rankrows if r['rank']==64)
    base_extra=full['parameters']['additional_inference']
    low,high=r64['paired_vs_full']['ci95_pp']
    lines.append(f"The highest observed success among tested ranks was rank {best['rank']} ({best['successes']}/256, {best['success_rate']*100:.1f}%). Rank 16 used {r16['parameters']['additional_inference']:,} additional inference parameters ({(1-r16['parameters']['additional_inference']/base_extra)*100:.1f}% fewer than rank 32) and reached {r16['success_rate']*100:.1f}%. Rank 64 added {r64['parameters']['additional_inference']-base_extra:,} parameters ({(r64['parameters']['additional_inference']/base_extra-1)*100:.1f}% more) for a paired change of {r64['paired_vs_full']['change_pp']:+.1f} points, with a 95% interval of {low:+.1f} to {high:+.1f}. The gain at the top of the tested range is uncertain on this panel. The single-seed rank sweep cannot establish a universal saturation threshold.")
    lines.append(f'''\nRemoving LoRA while retaining modulation changed success by {r0['paired_vs_full']['change_pp']:+.1f} percentage points. The simpler input-conditioned LoRA changed success by {inp['paired_vs_full']['change_pp']:+.1f} points while adding {inp['parameters']['additional_inference']-base_extra:,} deployed parameters relative to full. These comparisons preserve the observed skill cue and explicitly count the replacement projection.''')
    if full['successes'] > max(r0['successes'],inp['successes']):
        lines.append('\nThe combined policy outperformed both individual architectural variants in this seed, consistent with complementary contributions. The confidence intervals and any additional seed comparisons determine how robust that observation is.')
    else:
        lines.append('\nThe full model did not outperform both component variants in this seed, so these results do not establish that the two adaptation mechanisms improve skill acquisition jointly.')
    lines.append(f"\nThe deterministic ablation changed success by {det['paired_vs_full']['change_pp']:+.1f} points while removing {base_extra-det['parameters']['additional_inference']:,} deployed parameters and the {full['parameters']['posterior_encoder']:,}-parameter training posterior. The measured effect combines the latent pathway and its associated training losses.")
    if state['extra_decision']['run_extra_seeds']:
        lines.extend(['','## Additional matched training seeds','',
                      '| Architecture | Seed 44 | Seed 45 | Seed 46 | Mean (%) | Sample SD across training seeds (pp) | Mean paired difference vs full (pp) |',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for k in ('rank_32','rank_0','input_conditioning','deterministic'):
            variants=[next(r for r in results if r['variant']==k and r['seed']==seed and r['name']!='seed44/rank_32_reproduction') for seed in (44,45,46)]
            rates=np.array([r['success_rate']*100 for r in variants])
            delta=np.array([r['paired_vs_full']['change_pp'] for r in variants])
            lines.append(f"| {labels[k]} | {rates[0]:.1f}% | {rates[1]:.1f}% | {rates[2]:.1f}% | {rates.mean():.1f} | {rates.std(ddof=1):.1f} | {delta.mean():+.1f} |")
        lines.append('\nThe training-seed sample SD is separate from the Wilson and paired bootstrap intervals over evaluation episodes. Three seeds provide limited estimates of training variability.')
        for k in ('rank_0','input_conditioning','deterministic'):
            variants=[next(r for r in results if r['variant']==k and r['seed']==seed) for seed in (44,45,46)]
            delta=np.array([r['paired_vs_full']['change_pp'] for r in variants])
            below=int((delta<0).sum())
            lines.append(f"\n{labels[k]} had paired changes of {', '.join(f'{v:+.1f}' for v in delta)} points for seeds 44–46, with a mean of {delta.mean():+.1f} points and a training-seed sample SD of {delta.std(ddof=1):.1f} points. The full model had higher success in {below} of the three matched seeds.")
    elif state['extra_decision'].get('pending'):
        lines.append('\nThe primary seed-44 comparison is complete. Additional matched-seed runs and a rank-32 resource reproduction are scheduled; their results will be included in the final report.')
    else:
        lines.append('\nThe optional additional training seeds were omitted because the measured remaining GPU time could not accommodate all eight matched repeats. Conclusions concern the matched seed-44 runs.')
    lines.extend(['','## Reproducibility and deviations','',
        ('Both GPUs verified' if receipt is None else 'The supplied input receipt verifies') + ' all 451 original HDF5 hashes and the same frozen Base, reference, target membership, and benchmark protocol. The released rank-32 training log is truncated at its originally selected raw 3,000-update checkpoint. New runs save periodic optimizer snapshots for recovery. The frozen Base fingerprint and numerical equality with the skill disabled were checked for every checkpoint. All other domains and skill composition are outside this study.','',
        'Training time includes the original data-loading and frozen feature cache behavior. CUDA peak records are allocated tensor bytes, measured within training; they exclude external renderer memory. No full-run historical peak was available for the original released rank-32 checkpoint. The new training variants use the same optimizer, learning rate, and target exposure as the original reference. Initialization follows the original low-rank convention, so the number of sampled initialization values varies with rank.',''])
    (out/'RESULTS.md').write_text('\n'.join(lines).rstrip()+'\n')
    (out/'results.json').write_text(json.dumps(dict(complete=not primary_only,primary_only=primary_only,primary=primary,all_runs=results,
                                                    extra_decision=state['extra_decision']),indent=2)+'\n')
    flattened=[]
    for r in results:
        row={k:v for k,v in r.items() if k not in ('paired_outcomes','parameters','paired_vs_full','wilson95')}
        row.update(r['parameters'])
        row.update(wilson95_low=r['wilson95'][0],wilson95_high=r['wilson95'][1],
                   paired_change_pp=r['paired_vs_full']['change_pp'],
                   paired_ci95_low_pp=r['paired_vs_full']['ci95_pp'][0],
                   paired_ci95_high_pp=r['paired_vs_full']['ci95_pp'][1])
        flattened.append(row)
    with (out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flattened[0]))
        writer.writeheader();writer.writerows(flattened)
    print('Verified',len(results),'complete runs, nine primary configurations and all report figures.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--primary-only',action='store_true',help='Report the verified initial seed-44 comparison while additional runs continue')
    parser.add_argument('--receipt',type=Path,help='Verified input receipt for local runs under ARCHIVE/runs; omit for the archived two-GPU study')
    args=parser.parse_args()
    report(args.archive,args.out,args.primary_only,args.receipt)


if __name__=='__main__':
    main()
