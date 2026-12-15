"""Local publication-style figures from saved results, without smoothing."""
import csv,gzip,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .common import ROOT,read,save

NAMES={'frozen_sac':'Frozen','plain_sac_matched':'Matched SAC','intervention_only_sac':'Intervention',
    'recovery_guided_sac':'Old guided','frozen_sac_recoursescorer':'Frozen + scorer','qcrac_sac':'QCRAC',
    'scorer_no_task':'No task head','scorer_no_queue':'No queue'}
ORDER=list(NAMES);COLORS=['#333333','#0072B2','#009E73','#CC79A7','#E69F00','#D55E00','#56B4E9','#7B6A58']

def export(fig,name):
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/f'{name}.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(folder/f'{name}.pdf',bbox_inches='tight',facecolor='white');plt.close(fig)

def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(s) for s in stream]

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42})
    analysis=read(ROOT/'analysis.json');rows=analysis['aggregates']
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.2),layout='constrained')
    for i,profile in enumerate(['trace_frozen','trace_intervention']):
        select={r['method']:r for r in rows if r['split']=='independent' and r['profile']==profile}
        for j,(key,title) in enumerate([('success','Task success'),('contacts','Geometric contacts')]):
            ax=axes[i,j];vals=[select[m][key] for m in ORDER]
            ax.bar(range(8),vals,color=COLORS,width=.68)
            ax.set_xticks(range(8),[NAMES[m] for m in ORDER],rotation=35,ha='right')
            ax.set_ylabel('Episodes / 120');ax.set_title(f'{profile.replace("_"," ")} | {title}',loc='left')
            ax.set_ylim(0,120 if key=='success' else max(4,max(vals)+2))
            for x,y in enumerate(vals):ax.text(x,y+.8,str(y),ha='center',va='bottom',fontsize=8)
    export(fig,'independent_outcomes')
    fig,axes=plt.subplots(1,3,figsize=(11.6,3.1),layout='constrained')
    for name,label,color in [('recourse','Full model','#0072B2'),('recourse_no_queue','No queue','#D55E00')]:
        receipt=read(ROOT/'models'/name/'receipt.json');history=receipt['history'];epoch=[r['epoch'] for r in history]
        axes[0].plot(epoch,[r['loss'] for r in history],label=label,color=color,marker='o',ms=3)
        axes[1].plot(epoch,[r['task_mae'] for r in history],label=label,color=color,marker='o',ms=3)
        axes[2].plot(epoch,[r['ranking_regret'] for r in history],label=label,color=color,marker='o',ms=3)
    for ax,title in zip(axes,['Training multi-head loss','Grouped validation task MAE','Grouped validation ranking regret']):
        ax.set(xlabel='Epoch',title=title);ax.legend(fontsize=8)
    export(fig,'value_learning')
    from sklearn.metrics import precision_recall_curve,average_precision_score
    data=np.load(ROOT/'models/recourse/validation_predictions.npz');pred=data['prediction'];truth=data['truth']
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.1),layout='constrained')
    for j,title in enumerate(['Prefix infeasibility','Window infeasibility','Continuation infeasibility']):
        y=1-truth[:,j];p=1-pred[:,j];ax=axes[j]
        if y.sum():
            precision,recall,_=precision_recall_curve(y,p);ap=average_precision_score(y,p)
            ax.step(recall,precision,where='post',color='#0072B2',label=f'AUPRC = {ap:.3f}')
            ax.axhline(y.mean(),ls='--',lw=1,color='#777777',label=f'Prevalence = {y.mean():.3f}')
        else:ax.text(.5,.5,'No infeasible validation examples',ha='center',va='center',transform=ax.transAxes,wrap=True)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title=title);ax.legend(fontsize=8)
    export(fig,'unsafe_precision_recall')
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.1),layout='constrained')
    for method,color in [('plain_sac_matched','#0072B2'),('qcrac_sac','#D55E00')]:
        with (ROOT/'models'/method/'episodes.csv').open(encoding='utf-8') as stream:episodes=list(csv.DictReader(stream))
        xs=[];ys=[[],[],[]]
        for lo in range(0,400000,20000):
            group=[z for z in episodes if z['censored']=='False' and lo<int(z['approximate_global_step'])<=lo+20000]
            if not group:continue
            xs.append(lo+10000)
            ys[0].append(np.mean([z['success']=='True' for z in group]));ys[1].append(np.mean([float(z['task_reward']) for z in group]));ys[2].append(np.mean([float(z['waiting_s']) for z in group]))
        for j,ax in enumerate(axes):ax.plot(np.array(xs)/1000,ys[j],label=NAMES[method],color=color,marker='o',ms=3)
    for ax,title in zip(axes,['Completed training-episode success','Task return','Waiting time (s)']):
        ax.set(xlabel='Approximate physical steps (thousands)',title=title);ax.legend(fontsize=8)
    export(fig,'sac_training')
    methods=['frozen_sac','intervention_only_sac','frozen_sac_recoursescorer','qcrac_sac']
    keys=[('f2_511_target','511'),('f2_620_target','620'),('new4a_810005_1','810005'),('new4a_810011_1','810011')]
    fig,axes=plt.subplots(2,4,figsize=(15.2,6.8),layout='constrained')
    source=[]
    for j,(case,label) in enumerate(keys):
        folder=ROOT/'evaluation/key/trace_frozen';event=read(folder/'events'/f'{case}_frozen_sac.json')
        ax=axes[0,j]
        for p in event['polygons']:ax.add_patch(Polygon(p,fc='#e6e6e6',ec='#888888',lw=.7))
        ax.scatter(*event['goal'],marker='*',s=80,color='#444444',zorder=5,label='Goal')
        longest=[]
        for method in methods:
            color=COLORS[ORDER.index(method)];records=trace(folder/'traces'/f'{case}_{method}.jsonl.gz')
            states=np.array([z['state'] for z in records]+[records[-1]['state_after']]);t=np.arange(len(states))*.1
            if len(records)>len(longest):longest=records
            ax.plot(states[:,0],states[:,1],color=color,label=NAMES[method],lw=1.4)
            axes[1,j].step(t,states[:,3],where='post',color=color,label=NAMES[method],lw=1.2)
            first=next((z['t']+.1 for z in records if z['detected_ever']),None)
            if first is not None and method in ['frozen_sac','qcrac_sac']:
                axes[1,j].axvline(first,color=color,ls=':',alpha=.7,lw=1)
            source.append(dict(case_id=case,method=method,steps=len(records),first_detection_s=first,
                success=records[-1]['success'],collision=records[-1]['collision'],timeout=records[-1]['timeout']))
        target=[z['actuation_segments'][-1]['target_evaluator'] for z in longest if z['actuation_segments'][-1]['target_evaluator'] is not None]
        if target:
            target=np.asarray(target);ax.plot(target[:,0],target[:,1],ls='--',lw=.9,color='#8a7099',label='Evaluator target')
        ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f'Layout {label}')
        axes[1,j].set(xlabel='Time (s)',ylabel='Speed (m/s)',ylim=(-.03,2.05))
        if j==0:ax.legend(fontsize=7);axes[1,j].legend(fontsize=7)
    export(fig,'key_trajectories');save(ROOT/'figures/key_figure_sources.json',source)
    fig,axes=plt.subplots(4,4,figsize=(14.8,9.3),layout='constrained')
    timeline_methods=['frozen_sac','plain_sac_matched','qcrac_sac']
    for j,(case,label) in enumerate(keys):
        for method,style in zip(timeline_methods,['-','--','-.']):
            records=trace(ROOT/'evaluation/key/trace_frozen/traces'/f'{case}_{method}.jsonl.gz')
            time=np.array([z['t'] for z in records]);color=COLORS[ORDER.index(method)]
            chosen=[z for z in records if z['timing'].get('proposal_request') is not None]
            axes[0,j].step([z['t'] for z in chosen],[(z['timing']['proposal_request'][0]+1) for z in chosen],
                where='post',color=color,ls=style,lw=1.2,label=NAMES[method])
            controls=np.asarray([z['physical_input'] for z in records])
            for i in [1,2]:axes[i,j].step(time,controls[:,i-1],where='post',color=color,ls=style,lw=1.1)
            # Offset three binary traces so feedback takeovers remain legible.
            offset=timeline_methods.index(method)*1.3
            axes[3,j].step(time,[offset+float(z['applied_meta'].get('source')=='feedback') for z in records],
                where='post',color=color,ls=style,lw=1.1)
            detection=next((z['t']+.1 for z in records if z['detected_ever']),None)
            if method=='frozen_sac' and detection is not None:
                for i in range(4):axes[i,j].axvline(detection,color='#777777',ls=':',lw=.8)
        axes[0,j].set_title(f'Layout {label}',loc='left')
        axes[0,j].set_ylim(-.1,2.1)
        axes[3,j].set_yticks([.5,1.8,3.1],['Frozen','Matched SAC','QCRAC'],fontsize=7)
        axes[3,j].set_xlabel('Time (s)')
    for i,label in enumerate(['Requested speed (m/s)','Applied acceleration (m/s2)','Applied curvature (1/m)','Feedback active (0/1 per row)']):
        axes[i,0].set_ylabel(label)
    axes[0,0].legend(fontsize=7,loc='lower left')
    export(fig,'key_execution_timeline')
    probes=read(ROOT/'branch_outcomes/definition.json')['probes']
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),layout='constrained')
    outcome_styles={'Success':('#009E73','o'),'Contact':('#D55E00','X'),'Timeout':('#666666','s'),'Other flag':('#E69F00','^')}
    for ax,case,label in zip(axes,['new4a_810005_1','f2_620_target'],['810005','620']):
        probe=next(z for z in probes if z['case_id']==case and z['phase']=='early_route')
        y=np.asarray(probe['label']);finite=.4*y[:,0]*(.4*y[:,1]+.6*y[:,2])+1.2*y[:,3]
        learned=np.asarray(probe['score']);base=ROOT/'branch_outcomes'/f'{case}_{probe["tick"]}'
        shown=set()
        for i in range(6):
            row=read(base/f'action_{i}/result.json')
            outcome='Success' if row['success'] else 'Contact' if row['geometric_contact'] else 'Timeout' if row['timeout'] else 'Other flag'
            color,marker=outcome_styles[outcome]
            ax.scatter(learned[i]-learned[0],finite[i]-finite[0],color=color,marker=marker,s=55,
                label=outcome if outcome not in shown else None,zorder=3)
            ax.annotate(str(i),(learned[i]-learned[0],finite[i]-finite[0]),xytext=([-8,5,7,-9,6,-6][i],[7,7,-10,-9,6,9][i]),textcoords='offset points',fontsize=8)
            shown.add(outcome)
        ax.axhline(0,color='#bbbbbb',lw=.7);ax.axvline(0,color='#bbbbbb',lw=.7)
        ax.set(xlabel='Learned score gain over action 0',ylabel='Finite-model score gain over action 0',
            title=f'Layout {label}, request at {probe["tick"]*.1:.1f} s')
        ax.margins(.25);ax.ticklabel_format(style='sci',axis='x',scilimits=(-2,2));ax.legend(fontsize=8)
    export(fig,'branch_forecast_vs_outcome')
    print('Saved seven PNG/PDF figure pairs from real saved records')
if __name__=='__main__':main()
