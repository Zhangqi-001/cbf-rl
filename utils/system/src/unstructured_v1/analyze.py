"""Summaries and figures calculated exclusively from completed episode records."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .geometry import scene

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();root=a.run
    with (root/'summary.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    methods=list(dict.fromkeys(r['method'] for r in rows));groups=[[r for r in rows if r['method']==m] for m in methods]
    names={'sac_visible':'Visible','sac_naive_occlusion':'Naive occupancy','sac_proposed':'Memory occupancy',
           'planner_proposed':'Path follower + memory'}
    colors=['#0072B2','#E69F00','#009E73','#CC79A7'];stats=[]
    for m,rr in zip(methods,groups):
        successful=[r for r in rr if r['goal']=='True']
        stats.append(dict(method=m,actor=rr[0].get('actor','unknown'),episodes=len(rr),
            goals=len(successful),collisions=sum(r['collision']=='True' for r in rr),
            timeouts=sum(r['timeout']=='True' for r in rr),stalled=sum(r['stalled']=='True' for r in rr),
            episodes_with_backup_failure=sum(int(r['certificate_failures'])>0 for r in rr),
            backup_failure_steps=sum(int(r['certificate_failures']) for r in rr),
            qp_infeasible_steps=sum(int(r['qp_infeasible']) for r in rr),
            qp_numerical_failures=sum(int(r['qp_numerical_failures']) for r in rr),
            mean_success_time=float(np.mean([float(r['travel_time']) for r in successful])) if successful else None,
            mean_online_ms=float(np.mean([float(r['mean_online_ms']) for r in rr])),
            max_episode_p95_online_ms=max(float(r['p95_online_ms']) for r in rr),
            mean_acceleration_tv=float(np.mean([float(r['control_tv_acceleration']) for r in rr])),
            mean_curvature_tv=float(np.mean([float(r['control_tv_curvature']) for r in rr]))))
    with (root/'aggregate.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    (root/'aggregate.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    style=Path(__file__).resolve().parents[2]/'configs'/'publication.mplstyle'
    if style.exists():plt.style.use(style)
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10})
    fig,axes=plt.subplots(2,2,figsize=(8,5.8),layout='constrained')
    x=np.arange(len(methods));labels=[names.get(m,m) for m in methods]
    axes[0,0].bar(x-.18,[s['goals'] for s in stats],.36,label='Reached',color='#0072B2')
    axes[0,0].bar(x+.18,[s['collisions'] for s in stats],.36,label='Collision',color='#D55E00',hatch='//')
    axes[0,0].set(ylabel='Episodes',ylim=(0,max(s['episodes'] for s in stats)+2))
    axes[0,0].legend();axes[0,0].set_title(f"A  Outcomes ({stats[0]['episodes']} paired cases/method)")
    for j,(key,title,ylabel) in enumerate([
        ('travel_time','B  Successful episodes only','Travel time (s)'),
        ('control_tv_acceleration','C  Control variation','Acceleration TV (m/s²)'),
        ('mean_online_ms','D  Complete online step','Mean time per episode (ms)')]):
        ax=axes.flat[j+1]
        for i,rr in enumerate(groups):
            vals=[float(r[key]) for r in rr if r[key]!='']
            ax.scatter(i+np.linspace(-.12,.12,len(vals)),vals,s=12,color=colors[i],alpha=.7,marker=['o','s','^','D'][i])
            if vals:ax.plot([i-.2,i+.2],[np.mean(vals)]*2,color='black',lw=1.2)
        ax.set(title=title,ylabel=ylabel)
    for ax in axes.flat:ax.set_xticks(x,labels,rotation=12)
    for suffix in ['png','pdf']:fig.savefig(root/f'mechanism_summary.{suffix}',dpi=300)
    plt.close(fig)
    paths=sorted(root.glob('trace_*_sac_proposed.jsonl'))
    if paths:
        path=next((p for p in paths if int(p.name.split('_')[1])%2),paths[0])
        trace=[json.loads(line) for line in path.open()];seed=trace[0]['case_seed']
        polygons,start,goal,_=scene(trace[0]['family'],seed//2)
        fig,axes=plt.subplots(1,3,figsize=(10,3.4),layout='constrained');ax=axes[0]
        for poly in polygons:ax.fill(poly[:,0],poly[:,1],color='.7')
        xy=np.array([z['state'] for z in trace]);target=np.array([z['target'] for z in trace if z['target'] is not None])
        ax.plot(xy[:,0],xy[:,1],color='#0072B2',label='Vehicle')
        if len(target):ax.plot(target[:,0],target[:,1],'--',color='#D55E00',label='Target (evaluator)')
        snap=trace[min(20,len(trace)-1)];occ=np.array(snap['occupancy'])
        if len(occ):ax.scatter(occ[:,0],occ[:,1],s=2,color='.4',alpha=.25,label=f"Support at {snap['time']:.1f}s")
        ax.scatter(*start[:2],marker='o',color='black');ax.scatter(*goal,marker='*',s=60,color='black')
        ax.set(xlim=(0,22),ylim=(0,16),xlabel='x (m)',ylabel='y (m)',title=f'A  Case {seed}')
        ax.set_aspect('equal');ax.legend(fontsize=6)
        tt=[z['time'] for z in trace]
        axes[1].plot(tt,[z['nominal_action'][0] for z in trace],'--',color='.5',label='Nominal')
        axes[1].plot(tt,[z['executed_action'][0] for z in trace],color='#0072B2',label='Executed')
        axes[1].set(xlabel='Time (s)',ylabel='Acceleration (m/s²)',title='B  Actual control');axes[1].legend()
        axes[2].plot(tt,[z['backup_margin'] for z in trace],color='#009E73')
        axes[2].axhline(0,color='.4',ls='--',lw=.8)
        axes[2].set(xlabel='Time (s)',ylabel='Recovery-check margin (m)',title='C  Finite-horizon check')
        first=trace[-1]['first_reveal']
        if first is not None:
            for ax in axes[1:]:ax.axvline(first,color='#D55E00',ls=':',lw=1,label='First reveal')
        for suffix in ['png','pdf']:fig.savefig(root/f'trajectory_{seed}.{suffix}',dpi=300)
        plt.close(fig)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
