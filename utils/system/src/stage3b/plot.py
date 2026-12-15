"""Standalone scientific figures from saved evidence; no simulator truth in control."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT=Path('results/stage3b_20261105');OUT=ROOT/'figures'
METHODS=['base_sac_reference','primitive_heuristic','primitive_post_filter','primitive_pre_mask']
LABELS=['Base SAC','Primitive heuristic','PPO post-filter','PPO pre-mask']
COLORS=['#0072B2','#777777','#D55E00','#009E73']


def gz(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]
def save(fig,name):
    OUT.mkdir(exist_ok=True)
    for suffix in ['png','pdf']:fig.savefig(OUT/f'{name}.{suffix}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def scene(ax,metadata):
    for polygon in metadata['polygons']:ax.add_patch(Polygon(polygon,facecolor='#e3e5e7',edgecolor='#73777b',lw=.6))
    ax.scatter(*metadata['goal'],marker='*',s=80,color='#333333',label='Goal',zorder=5)
    ax.set(xlabel='x (m)',ylabel='y (m)',xlim=(0,22),ylim=(0,16),aspect='equal')
def car(ax,state,color):
    theta=state[2];rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    corners=np.array([[-.7,-.4],[.7,-.4],[.7,.4],[-.7,.4]])@rotation.T+state[:2]
    ax.add_patch(Polygon(corners,fill=False,edgecolor=color,lw=1.2,zorder=6))


def diagnosis():
    data=json.loads((ROOT/'stage3a_first_certificate_loss.json').read_text());r=data['representatives'][0]
    folder=ROOT/'stage3a_training_collisions_verified';name=f'{r["event_id"]}_{r["method"]}'
    tr=gz(folder/'traces'/f'{name}.jsonl.gz');meta=json.loads((folder/'events'/f'{name}.json').read_text())
    states=np.array([z['state'] for z in tr]+[tr[-1]['state_after']]);t=np.array([z['t'] for z in tr]);loss=r['first_empty_s'];i=int(round(loss/.1))
    fig=plt.figure(figsize=(10,5.1),layout='constrained');grid=fig.add_gridspec(3,2,width_ratios=[1.05,1])
    ax=fig.add_subplot(grid[:,0]);scene(ax,meta)
    ax.plot(states[:i+1,0],states[:i+1,1],color=COLORS[0],lw=2,label='Before first loss')
    ax.plot(states[i:,0],states[i:,1],color=COLORS[2],lw=2,label='After first loss')
    for index,color in [(0,'#333333'),(i,COLORS[2]),(-1,'#b2182b')]:car(ax,states[index],color)
    ax.scatter(*states[-1,:2],marker='x',s=55,color='#b2182b',zorder=7,label='Static contact')
    ax.set_title('(a) Exact replay: training seed 600068',loc='left');ax.legend(loc='lower left',fontsize=8)
    ys=[([z['valid_before'] for z in tr],'Valid full-library plans','(b) Feasible pool'),
        ([z['backup_margin'] for z in tr],'Chosen margin (m)','(c) Finite-horizon margin'),
        (states[:-1,3],'Speed (m/s)','(d) Actual vehicle speed')]
    for row,(values,label,title) in enumerate(ys):
        axis=fig.add_subplot(grid[row,1]);axis.plot(t,values,color=COLORS[0],lw=1.2)
        axis.axvline(loss,color=COLORS[2],ls='--',lw=1);axis.axhline(0,color='#888888',lw=.5)
        axis.set_ylabel(label);axis.set_title(title,loc='left',fontsize=10);axis.set_xlim(t[0],t[-1]+.1)
        if row==2:axis.set_xlabel('Simulation time (s)')
        else:axis.tick_params(labelbottom=False)
    save(fig,'training_failure_replay')


def final_figures():
    aggregate=json.loads((ROOT/'aggregate.json').read_text());fig,axes=plt.subplots(1,3,figsize=(11,3.1),layout='constrained')
    splits=['regression_development','regression_stage3a','fresh'];names=['Development regression','Stage 3A regression','Fresh layouts']
    for ax,split,title in zip(axes,splits,names):
        data=[next(r for r in aggregate if (r['split'],r['method'])==(split,m)) for m in METHODS]
        bars=ax.bar(np.arange(4),[r['success']/r['n']*100 for r in data],color=COLORS,width=.65)
        for bar,r in zip(bars,data):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f'{r["success"]}/{r["n"]}',ha='center',fontsize=9)
        ax.set(ylim=(0,112),xticks=range(4),xticklabels=['SAC','Rule','Post','Pre'],title=title)
        ax.set_ylabel('Success (%)' if ax is axes[0] else '')
    save(fig,'success_comparison')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
    for index,(field,ylabel) in enumerate([('invalid_fraction_with_options','Invalid proposal / feasible step (%)'),('mean_common_tv','Common-prefix control TV'),('p95_online_ms','Complete-loop P95 (ms)')]):
        for j,method in enumerate(METHODS):
            data=[next(r for r in aggregate if (r['split'],r['method'])==(s,method)) for s in splits]
            values=[r[field]*100 if field=='invalid_fraction_with_options' and r[field] is not None else r[field] for r in data]
            if all(v is None for v in values):continue
            axes[index].plot(range(3),values,marker='o',color=COLORS[j],label=LABELS[j],lw=1.5,ms=4)
        axes[index].set(xticks=range(3),xticklabels=['Dev.','3A reg.','Fresh'],ylabel=ylabel)
        if index==2:axes[index].axhline(100,color='#777777',ls='--',lw=1)
    axes[1].legend(fontsize=8,frameon=False);save(fig,'execution_and_cost')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
    for method,color,label in zip(METHODS[2:],COLORS[2:],LABELS[2:]):
        rows=list(csv.DictReader((ROOT/f'formal_{method}'/'episodes.csv').open()))
        end=np.array([int(r['step']) for r in rows]);success=np.array([r['success']=='True' for r in rows]);reward=np.array([float(r['reward']) for r in rows]);collision=np.array([r['collision']=='True' for r in rows])
        bins=np.arange(0,200001,10000);x=(bins[1:]+bins[:-1])/2/1000
        for ax,values in zip(axes[:2],[success*100,reward]):
            y=[np.mean(values[(end>a)&(end<=b)]) if ((end>a)&(end<=b)).any() else np.nan for a,b in zip(bins[:-1],bins[1:])]
            ax.plot(x,y,color=color,label=label,lw=1.5)
        ordered=np.argsort(end,kind='stable');axes[2].step(end[ordered]/1000,np.cumsum(collision[ordered]),where='post',color=color,label=label,lw=1.5)
    for ax,ylabel in zip(axes,['Training success (%)','Episode return','Cumulative collision flags']):ax.set(xlabel='Physical interactions (thousands)',ylabel=ylabel)
    axes[0].legend(fontsize=8,frameon=False);save(fig,'training_curves')
    outcomes=json.loads((ROOT/'paired_comparisons.json').read_text())
    fresh=next(r for r in outcomes if r['split']=='fresh' and r['reference']=='base_sac_reference' and r['candidate']=='primitive_pre_mask')
    candidates=fresh['lost_success']+fresh['gained_success']
    if not candidates:
        development=next(r for r in outcomes if r['split']=='regression_development' and r['reference']=='primitive_post_filter' and r['candidate']=='primitive_pre_mask')
        candidates=development['lost_success']+development['gained_success'];split='regression_development'
    else:split='fresh'
    if candidates:
        case=candidates[0];fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
        for ax,methods in zip(axes,[METHODS[:2],METHODS[2:]]):
            folder=ROOT/'evaluation'/split/methods[0];meta=json.loads((folder/'events'/f'{case}_{methods[0]}.json').read_text());scene(ax,meta)
            for method in methods:
                tr=gz(ROOT/'evaluation'/split/method/'traces'/f'{case}_{method}.jsonl.gz');states=np.array([r['state'] for r in tr]+[tr[-1]['state_after']]);j=METHODS.index(method)
                ax.plot(states[:,0],states[:,1],color=COLORS[j],lw=1.6,label=LABELS[j]);car(ax,states[-1],COLORS[j])
            ax.legend(fontsize=8,frameon=False,loc='lower left');ax.set_title(case,fontsize=10)
        save(fig,'paired_case_trajectory')
    events=[json.loads(p.read_text()) for p in (ROOT/'evaluation').glob('*/primitive_pre_mask/rows/*.json')]
    contacts=[r for r in events if r['geometric_contact']]
    if contacts:
        event=contacts[0];split=event['split'];case=event['case_id'];folder=ROOT/'evaluation'/split/'primitive_pre_mask'
        tr=gz(folder/'traces'/f'{case}_primitive_pre_mask.jsonl.gz');meta=json.loads((folder/'events'/f'{case}_primitive_pre_mask.json').read_text())
        fig=plt.figure(figsize=(10,5.2),layout='constrained');grid=fig.add_gridspec(3,2,width_ratios=[1.1,1]);ax=fig.add_subplot(grid[:,0]);scene(ax,meta)
        for method in [METHODS[0],*METHODS[2:]]:
            series=gz(ROOT/'evaluation'/split/method/'traces'/f'{case}_{method}.jsonl.gz');states=np.array([z['state'] for z in series]+[series[-1]['state_after']]);j=METHODS.index(method)
            ax.plot(states[:,0],states[:,1],color=COLORS[j],label=LABELS[j],lw=1.5);car(ax,states[-1],COLORS[j])
        if tr[-1]['target_evaluator'] is not None:
            target=np.array([z['target_before_evaluator'] for z in tr]+[tr[-1]['target_evaluator']]);ax.plot(target[:,0],target[:,1],color='#b79f00',ls=':',lw=1.5,label='Target (offline truth)')
        ax.legend(fontsize=7.5,loc='lower left',frameon=False);ax.set_title('(a) '+case,loc='left',fontsize=10)
        t=np.array([z['t'] for z in tr]);empty=next((z['t'] for z in tr if z['valid_plans']==0),None);reveal=next((z['t'] for z in tr if z['update'].get('first_detection')),None)
        for row in range(3):
            axis=fig.add_subplot(grid[row,1])
            if row==0:
                axis.step(t,[z['valid_plans'] for z in tr],where='post',color=COLORS[0],label='Full library');axis.step(t,[z['valid_slots'] for z in tr],where='post',color=COLORS[3],label='Compact slots');axis.set_ylabel('Valid options');axis.legend(fontsize=7,frameon=False)
            elif row==1:axis.plot(t,[z['state'][3] for z in tr],color=COLORS[3]);axis.set_ylabel('Speed (m/s)')
            else:
                axis.step(t,[z['unmasked_top1_slot'] for z in tr],where='post',ls=':',lw=.8,color='#777777',label='Unmasked mode');axis.step(t,[z['request_slot'] for z in tr],where='post',lw=1.2,color=COLORS[3],label='Masked choice');axis.step(t,[z['executed_slot'] for z in tr],where='post',lw=.8,color=COLORS[2],label='Executed slot');axis.set_ylabel('Slot ID');axis.set_xlabel('Simulation time (s)');axis.legend(fontsize=7,frameon=False,loc='upper left',bbox_to_anchor=(1.01,1))
            if empty is not None:axis.axvline(empty,ls='--',lw=.9,color=COLORS[2],label='First empty full library' if row==1 else None)
            if reveal is not None:axis.axvline(reveal,ls=':',lw=.9,color='#b79f00',label='First target detection' if row==1 else None)
            if row==1:axis.legend(fontsize=7,frameon=False,loc='upper left',bbox_to_anchor=(1.01,1))
            if row<2:axis.tick_params(labelbottom=False)
        save(fig,'evaluation_failure_execution')


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnosis-only',action='store_true');a=p.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    diagnosis()
    if not a.diagnosis_only:final_figures()
    print(str(OUT))


if __name__=='__main__':main()
