"""Compact scientific figures from preserved traces and paired metric tables."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .analyze import METHODS
from src.unstructured_v1.geometry import circle_rectangle_gap

COLORS=['#0072B2','#E69F00','#009E73']
LABELS=['Non-learning selector','SAC, common filter','SAC, recovery features']
STYLES=['-','--','-.']


def load(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(x) for x in f]


def save(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight');fig.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.close(fig)


def main():
    root=Path('results/stage3a_20261105');out=root/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
    # Diagnose the first measured loss of useful choices, rather than only the
    # final stopped pose. Samples were reconstructed from original actions.
    raw=list(csv.DictReader((root/'diagnosis/sampled_legal_choices.csv').open()))
    fig,axes=plt.subplots(2,2,figsize=(10,6.2),sharex=True)
    for ax,case in zip(axes.flat,['f1_622_target','f2_614_target','static_4','f2_620_target']):
        z=[r for r in raw if r['case_id']==case and r['method']=='dynamic_recovery_v0'];t=np.array([float(r['t']) for r in z])
        ax.plot(t,[int(r['old_useful_valid']) for r in z],label='Full-risk progress plans',color=COLORS[0])
        ax.plot(t,[int(r['static_useful_valid']) for r in z],label='Static-only progress plans',color=COLORS[1],ls='--')
        ax.plot(t,[int(r['static_departure_options']) for r in z],label='Short static departure options',color=COLORS[2],ls=':')
        ax.set_title(case);ax.set_ylabel('Number of candidate plans');ax.set_xlabel('Simulation time (s)');ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8);fig.tight_layout();save(fig,out,'diagnosis_legal_choices')
    # Compare original v0 and tested public layer for representative stalls.
    fig,axes=plt.subplots(2,2,figsize=(10,6.8))
    for ax,case in zip(axes.flat,['static_0','f1_622_target','f2_614_target','f2_620_target']):
        original=Path('results/stage2b_20261105/main_v0');old=load(original/'traces'/f'{case}_dynamic_recovery_v0.jsonl.gz')
        geo=json.loads((original/'events'/f'{case}_dynamic_recovery_v0.json').read_text())
        for poly in geo['polygons']:ax.add_patch(Polygon(poly,facecolor='.82',edgecolor='.4',lw=.6))
        xy=np.array([z['state'][:2] for z in old]);ax.plot(xy[:,0],xy[:,1],color='.35',label='Stage 2B v0',lw=1.3)
        for color,method,label,style in zip(COLORS,METHODS,LABELS,STYLES):
            p=root/'evaluation/development'/method/'traces'/f'{case}_{method}.jsonl.gz'
            if not p.exists():continue
            tr=load(p);xy=np.array([z['state'][:2] for z in tr]);ax.plot(xy[:,0],xy[:,1],color=color,label=label,lw=1.2,ls=style)
            reveal=next((z for z in tr if z['update'].get('first_detection')),None)
            if reveal:ax.scatter(*reveal['state'][:2],c=color,marker='o',s=18)
            stop=next((z for z in tr if z['t']>1 and z['state'][3]<.01),None)
            if stop:ax.scatter(*stop['state'][:2],c=color,marker='x',s=26)
        ax.scatter(*geo['goal'],marker='*',s=60,c='k');ax.set(xlim=(0,22),ylim=(0,16),aspect='equal',title=case,xlabel='x (m)',ylabel='y (m)')
    axes[0,0].legend(fontsize=7,loc='lower right');fig.tight_layout();save(fig,out,'paired_trajectories')
    # Add final outcomes and latency only when the real evaluation exists.
    if (root/'aggregate.json').exists():
        data=json.loads((root/'aggregate.json').read_text());fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        for ax,split in zip(axes,['development','unseen']):
            rows=[next(r for r in data if r['split']==split and r['method']==m) for m in METHODS]
            x=np.arange(3);ax.bar(x,[r['success'] for r in rows],color=COLORS[0],label='Success')
            ax.bar(x,[r['timeouts'] for r in rows],bottom=[r['success'] for r in rows],color='.8',label='Timeout')
            ax.bar(x,[r['flags'] for r in rows],bottom=[r['success']+r['timeouts'] for r in rows],color='#D55E00',label='Collision flag')
            for i,row in enumerate(rows):ax.text(i,row['success']-.8,str(row['success']),ha='center',va='top',c='white',weight='bold')
            ax.set_xticks(x,['Selector','Base SAC','Aware SAC']);ax.set(title=split.capitalize(),ylabel='Episodes',ylim=(0,25))
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.09),ncol=3,fontsize=8)
        fig.tight_layout();save(fig,out,'paired_outcomes')
        fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
        for ax,split in zip(axes,['development','unseen']):
            rows=[next(r for r in data if r['split']==split and r['method']==m) for m in METHODS]
            for i,(row,color) in enumerate(zip(rows,COLORS)):
                ax.plot([i,i],[row['mean_online_ms'],row['p95_online_ms']],color=color,lw=2)
                ax.scatter(i,row['mean_online_ms'],c=color,marker='o',s=35,label='Mean' if i==0 else None)
                ax.scatter(i,row['p95_online_ms'],c=color,marker='^',s=40,label='P95' if i==0 else None)
                ax.text(i,row['p95_online_ms']+3,f"{100*row['over_100ms_fraction']:.2f}% > 100 ms",ha='center',fontsize=7)
            ax.axhline(100,color='.3',ls='--',lw=.8,label='Control period')
            ax.set_xticks(np.arange(3),['Selector','Base SAC','Aware SAC'])
            ax.set(title=split.capitalize(),xlim=(-.45,2.45),ylim=(0,max(118,max(r['p95_online_ms'] for r in rows)+18)))
            ax.legend(fontsize=7);ax.grid(axis='y',alpha=.15)
        axes[0].set_ylabel('Complete online loop time (ms)')
        fig.tight_layout();save(fig,out,'online_latency')
        for case in ['f1_622_target','f2_614_target']:
            fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
            cfg=json.loads((root/'evaluation/development'/METHODS[0]/'config.json').read_text())
            for method,color,label,style in zip(METHODS,COLORS,LABELS,STYLES):
                tr=load(root/'evaluation/development'/method/'traces'/f'{case}_{method}.jsonl.gz')
                t=np.array([z['t'] for z in tr]);speed=[z['state'][3] for z in tr]
                gaps=[circle_rectangle_gap(np.array(z['state_after']),np.array(z['target_evaluator']),cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width']) for z in tr]
                axes[0,0].plot(t,speed,color=color,label=label,ls=style)
                axes[0,1].plot(t+.1,gaps,color=color,ls=style)
                axes[1,0].plot(t,[z['risk_before_action']['valid_moving_plans'] for z in tr],color=color,ls=style)
                axes[1,1].plot(t,[z['action'][1] for z in tr],color=color,ls=style)
                reveal=next((z['t'] for z in tr if z['update'].get('first_detection')),None)
                if reveal is not None:
                    for ax in axes.flat:ax.axvline(reveal,color=color,ls=':',alpha=.55,lw=.8)
            axes[0,0].set_ylabel('Ego speed (m/s)');axes[0,1].set_ylabel('Entity clearance to target (m)')
            axes[1,0].set_ylabel('Certified moving candidates');axes[1,1].set_ylabel('Executed curvature (1/m)')
            axes[0,1].axhline(0,c='.3',ls='--',lw=.7);axes[0,0].legend(fontsize=8)
            for ax in axes[1]:ax.set_xlabel('Simulation time (s)')
            for ax in axes.flat:ax.grid(alpha=.15)
            fig.suptitle(case+'; dotted lines: first detection',fontsize=10);fig.tight_layout();save(fig,out,'reveal_and_recovery_'+case)
    # Training returns are exploratory learning curves, never evaluation scores.
    fig,axes=plt.subplots(1,2,figsize=(10,3.5));any_curve=False
    for method,color,label,style in zip(METHODS[1:],COLORS[1:],LABELS[1:],STYLES[1:]):
        p=root/f'formal_{method}/episodes.csv'
        if not p.exists():continue
        rows=list(csv.DictReader(p.open()));x=np.array([int(r['step']) for r in rows]);y=np.array([float(r['reward']) for r in rows]);success=np.array([r['success']=='True' for r in rows],float)
        for ax,values in zip(axes,[y,success]):
            if len(values)>=25:ax.plot(x[24:],np.convolve(values,np.ones(25)/25,'valid'),color=color,label=label,ls=style)
        any_curve=True
    if any_curve:
        axes[0].set_ylabel('Training return, 25-episode mean');axes[1].set_ylabel('Training success, 25-episode mean')
        for ax in axes:ax.set_xlabel('Environment interactions');ax.legend(fontsize=8);ax.grid(alpha=.15)
        fig.tight_layout();save(fig,out,'learning_curves')
    else:plt.close(fig)


if __name__=='__main__':main()
