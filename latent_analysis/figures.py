"""Publication figures from the immutable raw latent-intervention study."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

from .geometry import BORDER, SIZE, WALL_X, WALL_HALF_WIDTH, DOORS, DOOR_HALF_SIZE, GOAL_RADIUS, WAYPOINT_RADIUS, crossing_events
from .metrics import load_batches

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,
                     'axes.titlesize':11,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':350})
TEAL='#007d81';RED='#b44b48';BLUE='#336da8';ORANGE='#ce801f';PURPLE='#7860a6';GRAY='#7b8490'
DOOR_COLORS={'upper':BLUE,'lower':ORANGE,'multiple':PURPLE,'no_crossing':GRAY}


def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight',facecolor='white')
    fig.savefig(out/f'{name}.png',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def sensitivity(summary,out):
    groups={r['condition']:r for r in summary['cube']['interventions']}
    x=np.array([0,.25,.5,1,1.5,2]);r=[groups[k] for k in ['zero','gaussian_0.25','gaussian_0.5','gaussian_1','gaussian_1.5','gaussian_2']]
    y=100*np.array([s['success'] for s in r]);ci=100*np.array([s['success_ci95'] for s in r])
    fig,ax=plt.subplots(figsize=(6.6,4.15),layout='constrained')
    ax.errorbar(x,y,yerr=[y-ci[:,0],ci[:,1]-y],marker='o',capsize=3,lw=1.5,color=TEAL,label='Trained stochastic policy (95% Wilson CI)')
    ax.scatter([1],[y[3]],s=120,facecolors='none',edgecolors=TEAL,lw=1.5,zorder=3)
    for i in (44,45,46):ax.axhline(100*groups[f'deterministic_{i}']['success'],color=GRAY,alpha=.25,lw=.8)
    det=groups['deterministic_pooled'];ax.axhline(100*det['success'],color='#414955',ls='--',label='Deterministic architecture (3 seeds)')
    ax.axhspan(*[100*v for v in det['success_ci95']],color=GRAY,alpha=.09)
    fixed=groups['fixed_pooled'];ax.axhline(100*fixed['success'],color=ORANGE,ls=':',lw=1.6,label='Three shared fixed codes (mean)')
    ax.set(xticks=x,xlabel='Private latent standard deviation σ',ylabel='Waypoint success (%)',title='Cube Waypoint · matched 256 held-out scenes')
    ax.set_ylim(max(0,min(ci.min(),100*det['success_ci95'][0])-4),min(102,max(ci.max(),100*det['success_ci95'][1])+4))
    ax.grid(axis='y',alpha=.15);ax.legend(fontsize=8,loc='best',frameon=False)
    save(fig,out,'figure1_cube_latent_sensitivity')


def cube_geometry(ax,row,axes=(0,1)):
    i,j=axes;start=np.array(row['start']);goal=np.array(row['goal']);way=np.array(row['waypoint'])
    ax.add_patch(Circle((way[i],way[j]),way[3],color='#f2bb32',alpha=.24,zorder=0))
    ax.add_patch(Circle((way[i],way[j]),way[3],fill=False,edgecolor='#b98c16',lw=.95,zorder=1))
    ax.scatter(start[i],start[j],marker='o',s=34,c='#16232e',zorder=5)
    ax.scatter(goal[i],goal[j],marker='*',s=90,c='#3c7947',edgecolors='white',linewidths=.5,zorder=5)
    ax.set(xlabel='xyz'[i]+' (m)',ylabel='xyz'[j]+' (m)');ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.13)


def cube_limits(ax,data,row,axes):
    path=np.concatenate(data);i,j=axes
    pts=np.vstack([path,np.array(row['start'])[None],np.array(row['goal'])[None],np.array(row['waypoint'][:3])[None]])
    margin=max(.025,row['waypoint'][3]+.005)
    ax.set_xlim(pts[:,i].min()-margin,pts[:,i].max()+margin);ax.set_ylim(pts[:,j].min()-margin,pts[:,j].max()+margin)


def room_geometry(ax,scene):
    ax.set_facecolor('#f8f9fa')
    for y0,y1 in [(BORDER,DOORS[0]-DOOR_HALF_SIZE),(DOORS[0]+DOOR_HALF_SIZE,DOORS[1]-DOOR_HALF_SIZE),(DOORS[1]+DOOR_HALF_SIZE,SIZE-BORDER)]:
        ax.add_patch(Rectangle((WALL_X-WALL_HALF_WIDTH,y0),2*WALL_HALF_WIDTH,y1-y0,facecolor='#5b6570',zorder=1))
    ax.add_patch(Rectangle((BORDER,BORDER),SIZE-2*BORDER,SIZE-2*BORDER,fill=False,edgecolor='#5b6570',lw=1.4))
    if scene['waypoint'] is not None:ax.add_patch(Circle(scene['waypoint'],WAYPOINT_RADIUS,facecolor='#e9bb43',edgecolor='#a47810',alpha=.35))
    if scene['keepout'] is not None:
        center,radius=scene['keepout'];ax.add_patch(Circle(center,radius,facecolor='#e77479',edgecolor='#ad363e',alpha=.36))
    ax.add_patch(Circle(scene['goal'],GOAL_RADIUS,facecolor='#7fb48a',edgecolor='#386e45',alpha=.22))
    ax.scatter(*scene['start'],c='#16232e',s=25,zorder=6);ax.scatter(*scene['goal'],c='#3c7947',marker='*',s=75,zorder=6)
    ax.set(xlim=(0,SIZE),ylim=(SIZE,0),xticks=[0,112,224],yticks=[0,112,224],xlabel='x (px)',ylabel='y (px)');ax.set_aspect('equal')


def success_handles():
    return [Line2D([0],[0],color=TEAL,lw=2,label='Success'),Line2D([0],[0],color=RED,ls='--',lw=1,label='Failure'),
            Line2D([0],[0],marker='o',color='#16232e',lw=0,label='Start'),Line2D([0],[0],marker='*',color='#3c7947',lw=0,label='Goal'),
            Line2D([0],[0],marker='o',color='#d6a52d',alpha=.6,lw=0,label='Waypoint')]


def example_data(archive,domain,keys):
    result={}
    for b,rs,ts in load_batches(archive/'plan.json',archive/'runs/initial',domain):
        if (b['task'],b['index']) in keys:result[(b['task'],b['index'])]=(b,rs,ts)
    return result


def cube_examples(archive,plan,summary,out,report):
    chosen=[(i,'Predefined') for i in plan['cube_predefined_examples']]
    outcome=next((r for r in summary['interpolation'] if r['example'].startswith('waypoint_outcome_selected') and not r['endpoint_routes']),None)
    if outcome and outcome['index'] not in [i for i,l in chosen]:chosen.append((outcome['index'],'Outcome-selected'))
    with (report/'scenes.csv').open() as f:
        mixed=[r for r in csv.DictReader(f) if r['domain']=='cube' and r['mixed']=='True' and int(r['index']) not in [i for i,l in chosen]]
    if mixed:
        selected=max(mixed,key=lambda r:float(r['all_cube_rms_m']))
        chosen.append((int(selected['index']),'Outcome-selected mixed'))
    data=example_data(archive,'cube',{('waypoint',i) for i,l in chosen})
    fig,axs=plt.subplots(2,len(chosen),figsize=(3.0*len(chosen),6.1),layout='constrained',squeeze=False)
    for col,(index,label) in enumerate(chosen):
        b,rs,ts=data[('waypoint',index)];pairs=[(r,t['cube']) for r,t in zip(rs,ts) if r['family']=='within']
        for ax,axes in zip(axs[:,col],[(0,1),(0,2)]):
            cube_geometry(ax,pairs[0][0],axes)
            for r,path in sorted(pairs,key=lambda p:p[0]['success']):
                ax.plot(path[:,axes[0]],path[:,axes[1]],color=TEAL if r['success'] else RED,
                        alpha=.63 if r['success'] else .53,lw=1.15 if r['success'] else .9,ls='-' if r['success'] else '--')
            cube_limits(ax,[p for r,p in pairs],pairs[0][0],axes)
        axs[0,col].set_title(f'{label} {index}\n{sum(r["success"] for r,p in pairs)}/16 successful')
    fig.legend(handles=success_handles(),loc='outside lower center',ncol=5,frameon=False)
    fig.suptitle('Cube trajectories from identical initial scenes',fontsize=14)
    save(fig,out,'figure2_cube_trajectory_diversity')


def room_examples(archive,plan,summary,out):
    rows=[]
    for task,indices in plan['tworoom_predefined_examples'].items():
        chosen=[(i,'Predefined same' if j==0 else 'Predefined cross') for j,i in enumerate(indices)]
        outcome=next((r for r in summary['interpolation'] if r['task']==task and r['label']=='outcome_selected' and r['endpoint_routes']),None)
        if outcome and outcome['index'] not in indices:chosen.append((outcome['index'],'Outcome-selected'))
        rows.append((task,chosen))
    data=example_data(archive,'tworoom',{(t,i) for t,c in rows for i,l in c})
    cols=max(len(c) for _,c in rows);fig,axs=plt.subplots(2,cols,figsize=(3.8*cols,7.6),layout='constrained',squeeze=False)
    for row,(task,chosen) in enumerate(rows):
        for col,(index,label) in enumerate(chosen):
            ax=axs[row,col];b,rs,ts=data[(task,index)];room_geometry(ax,b['scene'])
            pairs=[(r,t['positions']) for r,t in zip(rs,ts) if r['family']=='within']
            for r,path in sorted(pairs,key=lambda p:p[0]['success']):
                events=crossing_events(path);route='multiple' if len(events)>1 else events[0]['door'] if events else 'no_crossing'
                ax.plot(*path.T,color=DOOR_COLORS[route],lw=1.7 if r['success'] else .8,
                        alpha=.70 if r['success'] else .25,ls='-' if r['success'] else '--',zorder=3)
            ax.set_title(f'{task.title()} · {label} {index}\n{sum(r["success"] for r,p in pairs)}/16 successful')
        for ax in axs[row,len(chosen):]:ax.axis('off')
    handles=[Line2D([0],[0],color=c,label=k.replace('_',' ').title(),lw=2) for k,c in DOOR_COLORS.items()]
    handles += [Line2D([0],[0],color='black',label='Successful',lw=2),Line2D([0],[0],color='black',label='Failed',lw=1,ls='--')]
    handles += [Line2D([0],[0],marker='o',color='#16232e',lw=0,label='Start'),Line2D([0],[0],marker='*',color='#3c7947',lw=0,label='Goal'),Line2D([0],[0],marker='o',color='#d6a52d',alpha=.6,lw=0,label='Waypoint'),Line2D([0],[0],marker='o',color='#e77479',alpha=.6,lw=0,label='Keepout')]
    fig.legend(handles=handles,ncol=5,loc='outside lower center',frameon=False)
    fig.suptitle('TwoRoom navigation under 16 latent draws per scene',fontsize=14)
    save(fig,out,'figure3_tworoom_routes')


def interpolation(archive,domain,out):
    plan_path=archive/f'interpolation_{domain}_plan.json';plan=json.loads(plan_path.read_text())
    ex=plan['examples'];projections=[(0,1),(0,2)] if domain=='cube' else [(0,1)]
    nrows=len(ex)*len(projections)
    fig,axs=plt.subplots(nrows,2,figsize=(9.5 if domain=='cube' else 8.4,3.7*nrows),layout='constrained',squeeze=False)
    data={}
    for b,rs,ts in load_batches(plan_path,archive/'runs/interpolation',domain,'interpolation'):
        for r,t in zip(rs,ts):data.setdefault(r['example'],[]).append((b,r,t))
    cmap=plt.colormaps['viridis'];norm=Normalize(0,1);field='cube' if domain=='cube' else 'positions'
    for rr,e in enumerate(ex):
        records=data[e['example']]
        for pp,axes in enumerate(projections):
            for col,method in enumerate(('linear','spherical')):
                ax=axs[rr*len(projections)+pp,col]
                pairs=[(b,r,t[field]) for b,r,t in records if r['condition']==method]
                b,r,path=pairs[0]
                if domain=='cube':cube_geometry(ax,r,axes);cube_limits(ax,[t[field] for b,r,t in records],r,axes)
                else:room_geometry(ax,b['scene'])
                for b,r,path in sorted(pairs,key=lambda p:p[1]['alpha']):
                    ax.plot(path[:,axes[0]],path[:,axes[1]],color=cmap(r['alpha']),lw=2 if r['alpha'] in (0,1) else 1.25,
                            alpha=.95 if r['success'] else .65,ls='-' if r['success'] else '--',zorder=3)
                projection=f' · {"xyz"[axes[0]].upper()}{"xyz"[axes[1]].upper()}' if domain=='cube' else ''
                ax.set_title(f'{e["task"].title()} {e["index"]} · {e["label"].replace("_"," ")}\n{method.title()}{projection} ({sum(r["success"] for b,r,p in pairs)}/11 successful)')
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axs,shrink=.75,fraction=.04,pad=.10,aspect=35,label='Interpolation coefficient α')
    handles=[Line2D([0],[0],color='black',label='Successful',lw=2),Line2D([0],[0],color='black',label='Failed',lw=1,ls='--'),
             Line2D([0],[0],marker='o',color='#16232e',lw=0,label='Start'),Line2D([0],[0],marker='*',color='#3c7947',lw=0,label='Goal'),
             Line2D([0],[0],marker='o',color='#d6a52d',alpha=.6,lw=0,label='Waypoint')]
    if domain=='tworoom':handles.append(Line2D([0],[0],marker='o',color='#e77479',alpha=.6,lw=0,label='Keepout'))
    fig.legend(handles=handles,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle(f'{"Cube Waypoint" if domain=="cube" else "TwoRoom"} latent interpolation',fontsize=14)
    save(fig,out,f'figure4_interpolation_{domain}')


def quantitative(archive,report,out):
    with (report/'scenes.csv').open() as f:rows=list(csv.DictReader(f))
    groups=[('Cube', [r for r in rows if r['domain']=='cube']),('Room WP',[r for r in rows if r['domain']=='tworoom' and r['task']=='waypoint']),
            ('Room KO',[r for r in rows if r['domain']=='tworoom' and r['task']=='keepout'])]
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    def boxes(ax,groups,fields,scale,label):
        values=[];labels=[];colors=[];positions=[];centers=[]
        for index,((name,rs),f) in enumerate(zip(groups,fields)):
            center=index+1;counts=[];centers.append(center)
            for subset,color,offset in [('all',GRAY,-.19),('successful',TEAL,.19)]:
                q=[float(r[f'{subset}_{f}'])*scale for r in rs if r.get(f'{subset}_{f}')]
                counts.append(len(q))
                if q:values.append(q);colors.append(color);positions.append(center+offset)
            labels.append(f'{name}\n$n$={counts[0]}/{counts[1]}')
        b=ax.boxplot(values,positions=positions,widths=.30,patch_artist=True,showfliers=True,
                     medianprops={'color':'black'},flierprops={'marker':'o','markersize':2.5,'markerfacecolor':GRAY,'markeredgecolor':GRAY,'alpha':.45})
        for patch,c in zip(b['boxes'],colors):patch.set_facecolor(c);patch.set_alpha(.56)
        ax.set(xticks=centers,xticklabels=labels,xlim=(.45,len(groups)+.55),ylabel=label);ax.grid(axis='y',alpha=.18)
    boxes(axs[0,0],groups,['action_rms']*3,1,'Pairwise action RMS')
    boxes(axs[0,1],[('Cube path',groups[0][1]),('Gripper',groups[0][1]),('Approach',groups[0][1])],['cube_rms_m','ee_rms_m','approach_rms_m'],100,'Position RMS (cm, symlog)')
    axs[0,1].set_yscale('symlog',linthresh=.4)
    axs[0,1].set_ylim(bottom=0)
    axs[0,1].set_yticks([0,.1,.4,1,3,10],labels=['0','0.1','0.4','1','3','10'])
    boxes(axs[1,0],groups[1:],['position_rms_px']*2,1,'Position RMS (native px)')
    ax=axs[1,1]
    for name,rs in groups[1:]:
        h=[float(r['entropy']) for r in rs if r['cross_room']=='True' and r['both_feasible']=='True' and r['entropy']]
        ax.hist(h,bins=np.linspace(0,1,11),alpha=.52,label=f'{name} (n={len(h)})',color=BLUE if name=='Room WP' else ORANGE)
    ax.set(xlabel='Successful first-door entropy (bits)',ylabel='Number of scenes',xlim=(-.02,1.02));ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.legend(frameon=False)
    fig.legend(handles=[Line2D([0],[0],color=GRAY,lw=6,alpha=.56,label='All draws'),Line2D([0],[0],color=TEAL,lw=6,alpha=.56,label='Successful draws only')],
               ncol=2,loc='outside lower center',frameon=False)
    fig.suptitle('Within-scene behavioral diversity and route entropy',fontsize=14)
    save(fig,out,'figure5_diversity_and_entropy')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((a.archive/'plan.json').read_text());summary=json.loads((a.report/'summary.json').read_text())
    sensitivity(summary,a.out);cube_examples(a.archive,plan,summary,a.out,a.report);room_examples(a.archive,plan,summary,a.out)
    for domain in ('cube','tworoom'):interpolation(a.archive,domain,a.out)
    quantitative(a.archive,a.report,a.out)

if __name__=='__main__':main()
