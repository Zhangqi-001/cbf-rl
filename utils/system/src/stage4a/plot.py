"""Evidence figures; single-seed descriptive results, without invented CIs."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT=Path('results/stage4a_20261106')
OLD=Path('results/stage3e_20261106/formal/delay_aware_feedback_backup')
COLORS=['#777777','#0072B2','#D55E00','#009E73','#CC79A7']
LABELS={'frozen_sac':'Frozen SAC','plain_sac_finetune':'Plain adaptation',
    'recovery_guided_sac':'Recovery guided','nonlearning_reference':'Route reference','intervention_only_sac':'Intervention only'}


def read(path):return json.loads(Path(path).read_text())
def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(z) for z in stream]
def save(fig,name):
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(folder/f'{name}.png',dpi=400,bbox_inches='tight');plt.close(fig)
def map_axes(ax,polygons):
    for poly in polygons:ax.add_patch(Polygon(poly,fc='#dddddd',ec='#999999',lw=.6))
    ax.set(xlim=(0,22),ylim=(0,16),xlabel='x (m)',ylabel='y (m)');ax.set_aspect('equal')


def failure():
    data=read(ROOT/'pre_failure_diagnosis_dense.json')
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for i,case in enumerate(data['contact_cases']):
        tr=trace(case['trace']);event=read(OLD/'events'/f'{case["case_id"]}_delay_aware_feedback_backup.json')
        ax=axes[i,0];map_axes(ax,event['polygons'])
        x=np.array([r['state'] for r in tr]+[tr[-1]['state_after']])
        target=np.array([r['actuation_segments'][0]['target_before_evaluator'] for r in tr])
        ax.plot(x[:,0],x[:,1],c=COLORS[1],lw=1.5,label='Recorded ego')
        ax.plot(target[:,0],target[:,1],c='#444444',ls='--',lw=1,label='Target (offline truth)')
        for name,marker,color in [('first_no_backup_s','o',COLORS[2]),('first_unfavorable_rest_pose_s','s','#000000')]:
            index=min(round(case[name]/.1),len(tr)-1)
            ax.scatter(*x[index,:2],s=36,marker=marker,facecolors='none',edgecolors=color,lw=1.2,
                label='First no backup' if marker=='o' else 'Final rest region')
        ax.set_title(case['case_id']);ax.legend(loc='lower left',fontsize=7)
        ax=axes[i,1];exam=case['examined_states'];t=[r['t'] for r in exam]
        ax.plot(t,[r['speed'] for r in exam],c=COLORS[1],label='Ego speed')
        ax.set(xlabel='Recorded time (s)',ylabel='Speed (m/s)',ylim=(-.05,2.1))
        other=ax.twinx();other.step(t,[r['short_moving_candidates'] for r in exam],where='post',c=COLORS[2],lw=1,
            label='Short moving candidates');other.set_ylabel('Candidate count',color=COLORS[2]);other.set_ylim(bottom=0)
        ax.axvline(case['first_no_backup_s'],c='#777777',ls=':',lw=1,label='First no backup')
        ax.axvline(case['contact_s'],c='#000000',ls='--',lw=1,label='Contact')
        ax.legend(loc='upper right',fontsize=7)
    save(fig,'pre_failure_windows')


def training(cfg):
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for j,method in enumerate(['plain_sac_finetune','recovery_guided_sac','intervention_only_sac']):
        folder=ROOT/cfg['training_run_subdir']/method
        if not (folder/'run.json').exists():continue
        color=COLORS[[1,2,4][j]];label=LABELS[method]
        with (folder/'episodes.csv').open() as stream:episodes=list(csv.DictReader(stream))
        xs=np.array([int(z['step']) for z in episodes])/1000
        def smooth(key):
            v=np.array([float(z[key]) if z[key] not in ['True','False'] else float(z[key]=='True') for z in episodes])
            return np.array([v[max(0,k-19):k+1].mean() for k in range(len(v))])
        axes[0,0].plot(xs,smooth('task_reward'),c=color,label=label)
        axes[0,1].plot(xs,smooth('success'),c=color)
        progress=[json.loads(z) for z in (folder/'progress.jsonl').read_text().splitlines()]
        if progress[-1]['physical_steps']!=read(folder/'run.json')['physical_steps']:
            progress.append(read(folder/'run.json'))
        axes[1,0].plot([z['physical_steps']/1000 for z in progress],
            [100*z['no_valid_backup_steps']/z['physical_steps'] for z in progress],c=color)
        axes[1,1].plot([z['physical_steps']/1000 for z in progress],[z['training_collision_flags'] for z in progress],c=color)
    for ax in axes.flat:ax.set_xlabel('Physical interactions (thousands)')
    axes[0,0].set_ylabel('Task reward (20-episode mean)');axes[0,0].legend(fontsize=7)
    axes[0,1].set(ylabel='Training success (20-episode mean)',ylim=(-.02,1.02))
    axes[1,0].set_ylabel('Cumulative no-backup steps (%)')
    axes[1,1].set_ylabel('Cumulative training collision flags')
    save(fig,'training_curves')


def outcomes():
    aggregates=read(ROOT/'aggregate.json')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    components=[('success','Success','#0072B2'),('contacts','Contact','#D55E00'),
        ('conservative_only','Risk flag','#CC79A7'),('unresolved','Unresolved','#000000'),('timeouts','Timeout','#cccccc')]
    for split,ax in zip(['formal','fresh'],axes):
        rows=[r for r in aggregates if r['split']==split];x=np.arange(len(rows));bottom=np.zeros(len(rows))
        for field,label,color in components:
            counts=np.array([r[field] for r in rows]);heights=100*counts/np.array([r['n'] for r in rows])
            ax.bar(x,heights,bottom=bottom,color=color,label=label,width=.7)
            for i,(b,h,n) in enumerate(zip(bottom,heights,counts)):
                if h>4:ax.text(i,b+h/2,str(n),ha='center',va='center',fontsize=8,color='white' if field in ['success','contacts','unresolved'] else 'black')
            bottom+=heights
        ax.set(ylim=(0,100),ylabel='Episodes (%)',title=f'{"Historical regression" if split=="formal" else "Frozen new cases"} (n={rows[0]["n"]})')
        ax.set_xticks(x,[LABELS[r['method']] for r in rows],rotation=25,ha='right')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=5,frameon=False)
    save(fig,'matched_outcomes')


def execution():
    rows=[r for r in read(ROOT/'aggregate.json') if r['split']=='formal']
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained');x=np.arange(len(rows))
    for offset,key,label,color in [(-.18,'p95_complete_chain_ms','Full chain',COLORS[1]),(.18,'p95_executor_ms','Execution chain',COLORS[2])]:
        axes[0].bar(x+offset,[r[key] for r in rows],width=.34,color=color,label=label)
    axes[0].axhline(100,c='#444444',ls='--',lw=1);axes[0].set_ylabel('P95 runtime (ms)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    axes[1].bar(x,[100*r['no_backup_step_fraction'] for r in rows],color=[COLORS[i] for i in range(len(rows))]);axes[1].set_ylabel('No valid backup (% of control steps)')
    for ax in axes:ax.set_xticks(x,[LABELS[r['method']] for r in rows],rotation=25,ha='right')
    save(fig,'runtime_and_backup')


def key_cases():
    methods=['frozen_sac','plain_sac_finetune','recovery_guided_sac']
    if (ROOT/'evaluation/formal/intervention_only_sac/finished.json').exists():methods+=['intervention_only_sac']
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for i,case in enumerate(['f2_511_target','f2_620_target']):
        for j,method in enumerate(methods):
            color=COLORS[4 if method=='intervention_only_sac' else j]
            folder=ROOT/'evaluation/formal'/method;row=read(folder/'rows'/f'{case}_{method}.json')
            records=trace(row['trace']);event=read(folder/'events'/f'{case}_{method}.json')
            x=np.array([r['state'] for r in records]+[records[-1]['state_after']]);t=np.arange(len(x))*.1
            if j==0:map_axes(axes[i,0],event['polygons'])
            axes[i,0].plot(x[:,0],x[:,1],c=color,lw=1.2,label=LABELS[method])
            if row['geometric_contact']:axes[i,0].scatter(*x[-1,:2],marker='x',s=30,c=color,lw=1.2)
            if method=='recovery_guided_sac':
                target=np.array([z['actuation_segments'][0]['target_before_evaluator'] for z in records])
                axes[i,0].plot(target[:,0],target[:,1],c='#555555',ls='--',lw=.7,alpha=.7,label='Target (offline truth)')
            axes[i,1].plot(t,x[:,3],c=color,lw=1.2,label=LABELS[method])
            bad=np.array([r['timing']['continuation_scope']=='best_effort_no_valid_backup' for r in records])
            axes[i,2].step(t[:-1],j+.65*bad,where='post',c=color,lw=1.2)
            detected=next((r['t'] for r in records if r['detected_ever']),None)
            if detected is not None:axes[i,1].axvline(detected,c=color,ls=':',alpha=.6,lw=.7)
        axes[i,0].set_title(case);axes[i,0].legend(fontsize=7)
        axes[i,1].set(xlabel='Time (s)',ylabel='Speed (m/s)',ylim=(-.05,2.1),title='Dotted: first target detection')
        axes[i,2].set(xlabel='Time (s)',yticks=[j+.325 for j in range(len(methods))],yticklabels=[LABELS[m] for m in methods],
            title='Raised line = no valid backup')
    save(fig,'original_contact_comparison')


def feedback_alignment(folder=None,name='feedback_application_alignment'):
    folder=Path(folder) if folder is not None else ROOT/'mechanism_analysis'
    if not (folder/'aggregate.json').exists():return
    with (folder/'applied_probes.csv').open(encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(2,2,figsize=(9,5.8),layout='constrained')
    fig.suptitle('Open circles: no valid backup in the next observed 1 s',fontsize=10)
    for i,case in enumerate(['f2_511_target','f2_620_target']):
        for j,method in enumerate(['frozen_sac','plain_sac_finetune','recovery_guided_sac']):
            group=[r for r in rows if r['case_id']==case and r['method']==method and r['split']=='formal']
            if not group:continue
            t=[float(r['application_s']) for r in group];quality=[float(r['quality']) for r in group]
            axes[i,0].plot(t,quality,c=COLORS[j],lw=1,marker='.',ms=2.5,label=LABELS[method])
            b=[r for r in group if r['complete_next_1s']=='True' and r['no_backup_next_1s']=='True']
            axes[i,0].scatter([float(r['application_s']) for r in b],[float(r['quality']) for r in b],
                facecolors='none',edgecolors=COLORS[j],s=26,lw=.8)
        axes[i,0].set(xlabel='Actual command application (s)',ylabel='Finite recovery score',ylim=(-.02,1.02),title=case)
        axes[i,0].legend(fontsize=7)
        grouped=[r for r in read(folder/'aggregate.json') if r['split']=='formal']
        # The second column is common across cases: avoid repeating summaries.
        if i==0:
            x=np.arange(len(grouped));axes[i,1].bar(x,[100*r['applied_probe_fraction'] for r in grouped],color=[COLORS[k] for k in range(len(grouped))])
            axes[i,1].set(ylabel='Applied predictions / launched (%)',ylim=(0,100),title='Historical regression: prediction use')
            axes[i,1].set_xticks(x,[LABELS[r['method']] for r in grouped],rotation=25,ha='right')
        else:
            with (folder/'quality_bins.csv').open(encoding='utf-8') as stream:bins=list(csv.DictReader(stream))
            methods=[r['method'] for r in grouped];values=np.full((4,len(methods)),np.nan)
            labels={}
            for k,lower in enumerate([0.,.25,.5,.75]):
                for j,method in enumerate(methods):
                    r=next(r for r in bins if r['split']=='formal' and r['method']==method and float(r['quality_lower'])==lower)
                    n=int(r['complete_observed_1s_windows']);b=int(r['no_backup_windows'])
                    labels[k,j]=f'{b}/{n}'
                    if n:values[k,j]=100*b/n
            finite=values[np.isfinite(values)]
            upper=max(1.,float(np.ceil(finite.max()))) if finite.size else 1.
            ax=axes[i,1];im=ax.imshow(values,aspect='auto',cmap='cividis',vmin=0,vmax=upper)
            for (k,j),label in labels.items():ax.text(j,k,label,ha='center',va='center',fontsize=6.5,color='white' if values[k,j]<upper/2 else 'black')
            ax.set_yticks(range(4),['0–0.25','0.25–0.5','0.5–0.75','0.75–1']);ax.set_ylabel('Finite score bin')
            short={'frozen_sac':'Frozen','plain_sac_finetune':'Plain','recovery_guided_sac':'Guided','nonlearning_reference':'Route','intervention_only_sac':'Interv.'}
            ax.set_xticks(range(len(methods)),[short[m] for m in methods]);ax.set_title('No backup within 1 s: windows / observed',fontsize=9)
            fig.colorbar(im,ax=ax,label='Observed window frequency (%)',shrink=.8)
    save(fig,name)


def main():
    p=argparse.ArgumentParser();p.add_argument('--failure-only',action='store_true');a=p.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':10,'legend.frameon':False})
    failure()
    if not a.failure_only:
        assert (ROOT/'analysis_finished.json').exists()
        cfg=read('configs/stage4a.json');training(cfg);outcomes();execution();key_cases();feedback_alignment()


if __name__=='__main__':main()
