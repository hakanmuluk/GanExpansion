"""Analyze matched inference interventions, behavior and route diversity."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .geometry import crossing_events, min_wall_clearance, segment_circle_gap
from .metrics import approach, bootstrap, distance, load_batches, pairwise, wilson
from .plan import sha


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def csv_table(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


def enrich(batch,row,trace,geometry):
    r={k:v for k,v in row.items() if k!='fixed_probes'}
    r.update(domain=batch['domain'],task=batch['task'],index=batch['index'],reset_seed=batch['reset_seed'],
             private_norm=float(np.linalg.norm(row['skill_z'])),base_norm=float(np.linalg.norm(row['base_z'])))
    if batch['domain']=='tworoom':
        scene=batch['scene'];path=trace['positions'];events=crossing_events(path)
        route=[e['door'] for e in events]
        r.update(scene=scene,geometry=geometry[batch['task']][batch['index']],crossing_events=events,n_crossings=len(events),
                 first_door=route[0] if route else None,route='>'.join(route) if route else 'no_crossing',
                 route_class=('multiple' if len(route)>1 else route[0] if route else 'no_crossing'),
                 wall_clearance_px=min_wall_clearance(path),
                 keepout_clearance_px=segment_circle_gap(path,*scene['keepout']) if scene['keepout'] else None)
    return r


def avg(values):
    return float(np.mean(values)) if len(values) else None


def diversity(batch,rows,traces,successful):
    sel=[i for i,r in enumerate(rows) if r['family']=='within' and (not successful or r['success'])]
    result={'n':len(sel)}
    if not sel:return result
    metrics=['steps']+(['cube_path_length_m','ee_path_length_m','min_cube_waypoint_m','duration_seconds'] if batch['domain']=='cube' else ['path_length','wall_clearance_px','keepout_clearance_px'])
    result.update({key+'_mean':avg([rows[i][key] for i in sel if rows[i].get(key) is not None]) for key in metrics})
    if len(sel)<2:return result
    chosen=[traces[i] for i in sel]
    result['action_rms']=avg(pairwise([t['chunks'] for t in chosen],action=True))
    result['first_action_rms']=avg(pairwise([t['chunks'][0:1] for t in chosen],action=True,aligned=True))
    used=2 if batch['domain']=='tworoom' else 5
    result['executed_action_rms']=avg(pairwise([t['chunks'][:,:8,:used] for t in chosen],action=True))
    result['steps_sd']=float(np.std([rows[i]['steps'] for i in sel],ddof=1))
    if batch['domain']=='cube':
        result.update(cube_rms_m=avg(pairwise([t['cube'] for t in chosen])),
                      ee_rms_m=avg(pairwise([t['ee'] for t in chosen])),
                      approach_rms_m=avg(pairwise([approach(t['cube'],rows[i]['waypoint'][:3]) for i,t in zip(sel,chosen)])),
                      seconds_sd=float(np.std([rows[i]['duration_seconds'] for i in sel],ddof=1)))
    else:
        result['position_rms_px']=avg(pairwise([t['positions'] for t in chosen]))
    return result


def scene_summary(batch,rows,traces):
    within=[r for r in rows if r['family']=='within'];n=len(within)
    assert n==16
    good=[r for r in within if r['success']];k=len(good)
    result=dict(domain=batch['domain'],task=batch['task'],index=batch['index'],n=n,successes=k,success_probability=k/n,
                success_ci95=wilson(k,n),mixed=0<k<n,all_success=k==n,no_success=k==0)
    for subset in ('all','successful'):
        result.update({f'{subset}_{key}':val for key,val in diversity(batch,rows,traces,subset=='successful').items()})
    if batch['domain']=='tworoom':
        upper=sum(r['first_door']=='upper' for r in good);lower=sum(r['first_door']=='lower' for r in good)
        counts=[upper,lower];total=sum(counts)
        strict=[r for r in good if r['strict']]
        single=[r for r in good if r['n_crossings']==1]
        strict_single=[r for r in strict if r['n_crossings']==1]
        # Entropy uses first completed crossing, conditional on task success
        # and a crossing. Report single-cross alternatives separately.
        entropy=-sum(p*np.log2(p) for count in counts if count and (p:=count/total)) if total else None
        result.update(**within[0]['geometry'],strict_successes=len(strict),successful_upper=upper,successful_lower=lower,
                      successful_no_crossing=k-total,successful_multiple=sum(r['n_crossings']>1 for r in good),
                      successful_single_upper=sum(r['first_door']=='upper' for r in single),
                      successful_single_lower=sum(r['first_door']=='lower' for r in single),
                      successful_crossing_n=total,entropy=float(entropy) if entropy is not None else None,
                      both_routes=upper>0 and lower>0,both_single_routes={r['first_door'] for r in single}=={'upper','lower'},
                      both_strict_single_routes={r['first_door'] for r in strict_single}=={'upper','lower'})
    return result


def probe_summary(batch,raw_rows):
    result=[]
    for row in raw_rows:
        for probe in row['fixed_probes']:
            p=dict(domain=batch['domain'],task=batch['task'],index=batch['index'],id=row['id'],chunk_index=probe['chunk_index'],
                   model_seed=row.get('model_seed'),native_chunk_max_abs_delta=probe['native_chunk_max_abs_delta'],
                   identical_actor_max_abs_delta=probe['identical_actor_max_abs_delta'])
            for name in ('private','base','gate_off_base'):
                chunks=np.array(probe[f'raw_{name}_chunks']);deployed=chunks.copy()
                deployed[...,4]=np.where(deployed[...,4]>=0,1,-1)
                p[f'{name}_raw_rms']=avg(pairwise(chunks,action=True,aligned=True))
                p[f'{name}_deployed_rms']=avg(pairwise(deployed,action=True,aligned=True))
                used=2 if batch['domain']=='tworoom' else 5
                p[f'{name}_executed_rms']=avg(pairwise(deployed[:,:8,:used],action=True,aligned=True))
                p[f'{name}_max_delta']=float(np.max(np.abs(chunks-chunks[:1])))
            result.append(p)
    return result


def repeat_summary(batch,rows,traces):
    original=next((i for i,r in enumerate(rows) if r['id']=='within_00'),None)
    if original is None:return []
    output=[];a=rows[original];ta=traces[original]
    for i,b in enumerate(rows):
        if b['family']!='repeat':continue
        tb=traces[i];p=dict(domain=batch['domain'],task=batch['task'],index=batch['index'],id=b['id'],
            identical_initial_rgb=a['initial_rgb_sha256']==b['initial_rgb_sha256'],
            identical_initial_marker=a['initial_marked_sha256']==b['initial_marked_sha256'],
            identical_initial_state=a.get('initial_state_sha256')==b.get('initial_state_sha256') if batch['domain']=='cube' else None,
            same_success=a['success']==b['success'],step_difference=abs(a['steps']-b['steps']),
            action_rms=distance(ta['chunks'],tb['chunks'],action=True),
            first_action_max_delta=float(np.max(np.abs(ta['chunks'][0]-tb['chunks'][0]))))
        for field in ('cube','ee','positions'):
            if field in ta:p[f'{field}_rms']=distance(ta[field],tb[field])
        output.append(p)
    return output


def intervention_summary(rows):
    groups={}
    for r in rows:
        if r['family']=='intervention':groups.setdefault(r['condition'],[]).append(r)
    base=np.array([r['success'] for r in sorted(groups['gaussian_1'],key=lambda r:r['index'])],float)
    summary=[]
    metrics=('success','visited','released_success','native_success','min_cube_waypoint_m','cube_path_length_m','ee_path_length_m','steps','duration_seconds')
    for label,items in list(groups.items())+[(k,[r for n,g in groups.items() if n.startswith(prefix) for r in g]) for k,prefix in
                                            [('fixed_pooled','fixed_'),('deterministic_pooled','deterministic_')]]:
        by_scene={i:[r for r in items if r['index']==i] for i in range(256)}
        assert all(by_scene.values())
        per_scene={m:[avg([r[m] for r in group]) for group in by_scene.values()] for m in metrics}
        successes=sum(r['success'] for r in items);n=len(items)
        s=dict(condition=label,episodes=n,scenes=256,successes=successes,success=avg(per_scene['success']),
               success_ci95=wilson(successes,n) if n==256 else bootstrap(per_scene['success'])['ci95'],
               ci_method='Wilson' if n==256 else 'scene bootstrap',paired_success_diff=bootstrap(np.array(per_scene['success'])-base))
        s.update({m:bootstrap(v) for m,v in per_scene.items() if m!='success'})
        summary.append(s)
    return summary


def aggregate_scenes(scenes):
    metric_names=['success_probability','mixed','all_success','no_success','all_action_rms','successful_action_rms',
                  'all_first_action_rms','successful_first_action_rms','all_executed_action_rms','successful_executed_action_rms','all_steps_sd','successful_steps_sd',
                  'all_cube_rms_m','successful_cube_rms_m','all_ee_rms_m','successful_ee_rms_m',
                  'all_approach_rms_m','successful_approach_rms_m','all_seconds_sd','successful_seconds_sd',
                  'all_position_rms_px','successful_position_rms_px']
    s=dict(scenes=len(scenes),rollouts=16*len(scenes),successful_rollouts=sum(r['successes'] for r in scenes),
           success_variation_counts={k:sum(r[k] for r in scenes) for k in ('mixed','all_success','no_success')})
    metric_names.extend(sorted({key for r in scenes for key in r if key.endswith('_mean')}))
    s.update({k:bootstrap([r.get(k) for r in scenes]) for k in metric_names if any(k in r for r in scenes)})
    return s


def route_aggregate(scenes):
    s=dict(scenes=len(scenes),successful_rollouts=sum(r['successes'] for r in scenes),
           successful_upper=sum(r['successful_upper'] for r in scenes),successful_lower=sum(r['successful_lower'] for r in scenes),
           successful_no_crossing=sum(r['successful_no_crossing'] for r in scenes),
           successful_multiple=sum(r['successful_multiple'] for r in scenes),
           strict_successes=sum(r['strict_successes'] for r in scenes),
           success_probability=bootstrap([r['success_probability'] for r in scenes]),
           entropy=bootstrap([r['entropy'] for r in scenes]),
           entropy_observed_successful_crossings=sum(r['successful_crossing_n'] for r in scenes))
    for k in ('both_routes','both_single_routes','both_strict_single_routes'):
        s[k+'_count']=sum(r[k] for r in scenes)
        s[k]=bootstrap([r[k] for r in scenes])
    n=s['successful_upper']+s['successful_lower']
    s['upper_frequency_conditional_success_and_crossing']=s['successful_upper']/n if n else None
    s['upper_frequency_scene_bootstrap']=bootstrap([r['successful_upper']/r['successful_crossing_n'] for r in scenes if r['successful_crossing_n']])
    return s


def grouped_bootstrap(rows,fields):
    scenes={i:[r for r in rows if r['index']==i] for i in sorted({r['index'] for r in rows})}
    return {field:bootstrap([avg([r[field] for r in g if r.get(field) is not None]) for g in scenes.values()])
            for field in fields if any(r.get(field) is not None for r in rows)}


def interpolation_summary(archive,domain,initial,geometry):
    plan=archive/f'interpolation_{domain}_plan.json';records=[];s=[]
    meta=json.loads(plan.read_text())['examples']
    assert json.loads(plan.read_text())['initial_plan_sha256']==sha(archive/'plan.json')
    for batch,rows,traces in load_batches(plan,archive/'runs/interpolation',domain,'interpolation'):
        prior=initial[(batch['task'],batch['index'])]
        prior_rows,prior_traces=prior
        for row,trace in zip(rows,traces):
            r=enrich(batch,row,trace,geometry)
            assert r['initial_rgb_sha256']==prior_rows[0]['initial_rgb_sha256']
            assert r['initial_marked_sha256']==prior_rows[0]['initial_marked_sha256']
            if domain=='cube':assert r['initial_state_sha256']==prior_rows[0]['initial_state_sha256']
            if r['alpha'] in (0,1):
                i=next(i for i,p in enumerate(prior_rows) if p['id']==r['endpoint_ids'][int(r['alpha'])])
                field='cube' if domain=='cube' else 'positions'
                r['endpoint_same_success']=r['success']==prior_rows[i]['success']
                r['endpoint_path_rms']=distance(trace[field],prior_traces[i][field])
            records.append((r,trace))
    for example in meta:
        for method in ('linear','spherical'):
            values=sorted([(r,t) for r,t in records if r['example']==example['example'] and r['condition']==method],key=lambda pair:pair[0]['alpha'])
            rs,ts=zip(*values);field='cube' if domain=='cube' else 'positions'
            adjacent=[distance(a[field],b[field]) for a,b in zip(ts[:-1],ts[1:])]
            s.append(dict(**example,method=method,successes=sum(r['success'] for r in rs),intermediate_successes=sum(r['success'] for r in rs[1:-1]),
                          success_by_alpha=[r['success'] for r in rs],strict_successes=sum(r['strict'] for r in rs) if domain=='tworoom' else None,
                          strict_success_by_alpha=[r['strict'] for r in rs] if domain=='tworoom' else [],latent_norms=[r['private_norm'] for r in rs],
                          adjacent_path_rms=adjacent,route_by_alpha=[r['route'] for r in rs] if domain=='tworoom' else [],
                          endpoint_same_success=[rs[0]['endpoint_same_success'],rs[-1]['endpoint_same_success']],
                          endpoint_repeat_path_rms=[rs[0]['endpoint_path_rms'],rs[-1]['endpoint_path_rms']]))
    return [r for r,t in records],s


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--domain',choices=('cube','tworoom','both'),default='both')
    p.add_argument('--skip-interpolation',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    g=json.loads((a.archive/'inputs/geometry_feasibility.json').read_text())['tasks']
    summary={};episodes=[];scenes=[];probes=[];repeats=[];interpolations=[];interp_episodes=[]
    for domain in ('cube','tworoom') if a.domain=='both' else (a.domain,):
        domain_rows=[];domain_scenes=[];domain_probes=[];domain_repeats=[];initial={}
        for batch,raw,traces in load_batches(a.archive/'plan.json',a.archive/'runs/initial',domain):
            enriched=[enrich(batch,r,t,g) for r,t in zip(raw,traces)]
            domain_rows.extend(enriched);initial[(batch['task'],batch['index'])]=(enriched,traces)
            if any(r['family']=='within' for r in enriched):domain_scenes.append(scene_summary(batch,enriched,traces))
            domain_probes.extend(probe_summary(batch,raw));domain_repeats.extend(repeat_summary(batch,enriched,traces))
        assert len(domain_rows)==(4176 if domain=='cube' else 2080)
        s=dict(episodes=len(domain_rows),same_initial_fingerprints_verified=True)
        if domain=='cube':s['interventions']=intervention_summary(domain_rows)
        for task in ('waypoint',) if domain=='cube' else ('waypoint','keepout'):
            chosen=[r for r in domain_scenes if r['task']==task];assert len(chosen)==64
            info=aggregate_scenes(chosen)
            if domain=='tworoom':
                info['strata']={k:aggregate_scenes([r for r in chosen if r['cross_room']==v]) for k,v in [('same_room',False),('cross_room',True)]}
                info['routes']={k:route_aggregate([r for r in chosen if predicate(r)]) for k,predicate in [
                    ('all',lambda r:True),('cross_room',lambda r:r['cross_room']),
                    ('cross_room_both_feasible',lambda r:r['cross_room'] and r['both_feasible']),
                    ('required_crossing_both_feasible',lambda r:r['both_feasible']),
                    ('cross_room_both_native_feasible',lambda r:r['cross_room'] and r['both_native_feasible'])]}
                info['geometry_panel_counts']={k:sum(r[k] for r in g[task]) for k in ('cross_room','required_crossing','both_feasible','both_native_feasible')}
            pr=[r for r in domain_probes if r['task']==task and r['model_seed'] is None]
            names=[f'{v}_{m}' for v in ('private','base','gate_off_base') for m in ('raw_rms','deployed_rms','executed_rms','max_delta')]
            info['fixed_context_probe']=dict(contexts=len(pr),**grouped_bootstrap(pr,names),
                native_chunk_max_abs_delta=max(r['native_chunk_max_abs_delta'] for r in pr),
                identical_actor_max_abs_delta=max(r['identical_actor_max_abs_delta'] for r in pr),
                initial_only=grouped_bootstrap([r for r in pr if r['chunk_index']==0],names))
            rr=[r for r in domain_repeats if r['task']==task]
            info['repeat_controls']=dict(episodes=len(rr),outcome_matches=sum(r['same_success'] for r in rr),
                max_step_difference=max(r['step_difference'] for r in rr),max_first_action_delta=max(r['first_action_max_delta'] for r in rr),
                **grouped_bootstrap(rr,['step_difference','action_rms','cube_rms','ee_rms','positions_rms']))
            s[task]=info
        if domain=='cube':
            det=[r for r in domain_probes if r['model_seed'] is not None]
            s['deterministic_probe']=dict(contexts=len(det),max_private_delta=max(r['private_max_delta'] for r in det),
                    max_active_base_delta=max(r['base_max_delta'] for r in det),max_gate_off_base_delta=max(r['gate_off_base_max_delta'] for r in det))
        if not a.skip_interpolation:
            ir,isum=interpolation_summary(a.archive,domain,initial,g)
            interp_episodes.extend(ir);interpolations.extend(isum)
        summary[domain]=s;episodes.extend(domain_rows);scenes.extend(domain_scenes);probes.extend(domain_probes);repeats.extend(domain_repeats)
        print(domain,len(domain_rows),'verified',flush=True)
    summary['interpolation']=interpolations
    if 'cube' in summary:
        historical=json.loads((a.archive/'inputs/historical_waypoint_ablations.json').read_text())['all_runs']
        comparison=[]
        for key,name in [('gaussian_1','seed44/rank_32'),*[(f'deterministic_{seed}',f'seed{seed}/deterministic') for seed in (44,45,46)]]:
            previous=next(r for r in historical if r['name']==name)
            now=np.array([r['success'] for r in sorted([r for r in episodes if r['domain']=='cube' and r['family']=='intervention' and r['condition']==key],key=lambda r:r['index'])],int)
            then=np.array(previous['paired_outcomes'],int)
            assert now.shape==then.shape==(256,)
            comparison.append(dict(condition=key,historical_successes=int(then.sum()),current_successes=int(now.sum()),
                                   matched_outcomes=int((now==then).sum()),paired_difference=bootstrap(now-then)))
        summary['cube']['historical_reproduction']=comparison
        summary['cube']['historical_training_seed_results']=[dict(name=r['name'],seed=r['seed'],successes=r['successes'],trials=r['trials'],checkpoint_sha256=r['checkpoint_sha256'])
            for r in historical if r['variant'] in ('rank_32','deterministic') and 'reproduction' not in r['name']]
    if 'tworoom' in summary and not a.skip_interpolation:
        for task,expected in [('waypoint',181),('keepout',196)]:
            reference=json.loads((a.archive/f'runs/reference/tworoom/{task}.json').read_text())
            assert reference['protocol_sha256']==sha(a.archive/'inputs/tworoom_confirmation.json')
            summary['tworoom'][task]['native_reference']=dict(**reference['all'],historical_successes=expected)
    for name,records in [('episodes',episodes),('scenes',scenes),('fixed_context_probes',probes),('repeat_controls',repeats),('interpolation_episodes',interp_episodes),('interpolation_summary',interpolations)]:
        csv_table(a.out/f'{name}.csv',records)
    if 'cube' in summary:csv_table(a.out/'cube_interventions.csv',summary['cube']['interventions'])
    dump(a.out/'summary.json',summary)

if __name__=='__main__':main()
