"""Unsmoothed conditional outcomes, heldout predictions and actual branches."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.text import Text
import numpy as np

from .common import read, save, sha
from .decision_consequence_analysis import groups, map_mean
from .scenes import scene


COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#555555']
NAMES={'original':'Original','static':'Static score','joint_value':'Joint value',
    'no_task_value':'No task value','no_explicit_queue':'No explicit queue'}


def trace(outcome):
    with gzip.open(outcome['trace'],'rt',encoding='utf-8') as stream:
        return [json.loads(line) for line in stream][outcome['trace_start']:]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--data',nargs='+')
    p.add_argument('--config')
    p.add_argument('--coverage-dataset',action='store_true')
    p.add_argument('--output')
    args=p.parse_args()
    root=Path(args.root)
    assert not (root/'release_manifest.json').exists(),'Result root is frozen'
    if args.coverage_dataset:
        assert args.config,'The expanded dataset requires its declared configuration'
        from .consequence_coverage_learning import dataset
        cfg=read(args.config)
        assert Path(cfg['result_root']).resolve()==root.resolve()
        data=dataset(cfg,root)
    else:
        assert args.data,'Provide --data or --coverage-dataset --config'
        data=groups(args.data)
    output=Path(args.output) if args.output else root/'figures'
    output.mkdir(exist_ok=False)
    summary=read(root/'analysis/data_summary.json')
    for split in ['training','validation']:
        rows=[r for r in data if r['split']==split]
        assert len(rows)==summary['splits'][split]['states']
        assert len({r['map_group'] for r in rows})==summary['splits'][split]['maps']
    fits=read(root/'models/completed.json') if (root/'models/completed.json').exists() else None
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    files=[]

    def export(fig,name,gray):
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        box=fig.bbox
        ignored=set()
        for ax in fig.axes:
            for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
                lo,hi=sorted(limits)
                for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                    # Matplotlib retains locator Text objects outside limits;
                    # Axis.draw skips these ticks, so they are not rendered.
                    if not lo<=tick.get_loc()<=hi:
                        ignored.update([tick.label1,tick.label2])
        for text in fig.findobj(match=Text):
            if text not in ignored and text.get_visible() and text.get_text():
                bounds=text.get_window_extent(renderer)
                assert bounds.x0>=-1 and bounds.y0>=-1 and bounds.x1<=box.x1+1 and bounds.y1<=box.y1+1,(name,text.get_text())
        stem=name+('_gray' if gray else '')
        for extension in ['png','pdf']:
            target=output/f'{stem}.{extension}'
            fig.savefig(target,dpi=320)
            files.append(dict(path=target.as_posix(),sha256=sha(target)))
        plt.close(fig)

    for gray in [False,True]:
        colors=['#111111','#777777','#AAAAAA','#444444','#999999'] if gray else COLORS
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),layout='constrained')
        for ax,split in zip(axes,['training','validation']):
            s=summary['splits'][split]
            labels=['Success gain','Success loss','Contact added','Contact removed']
            values=[s['any_success_gain_states'],s['any_success_loss_states'],
                s['any_contact_added_states'],s['any_contact_removed_states']]
            bars=ax.bar(np.arange(4),values,color=colors[:4],edgecolor='white')
            for bar,pattern in zip(bars,['','//','xx','..']):
                bar.set_hatch(pattern)
            ax.bar_label(bars,padding=2,fontsize=7)
            ax.set_xticks(np.arange(4),labels,rotation=25,ha='right')
            ax.set_ylim(0,max(1,max(values))*1.25)
            ax.set_ylabel('Decision states with an alternative')
            ax.set_title(f'{split.capitalize()}: {s["states"]} states, {s["maps"]} maps',fontsize=9)
        export(fig,'01_task_effect_coverage',gray)

        validation=[r for r in data if r['split']=='validation']
        methods=['original','static']
        choices={'original':[r['original'] for r in validation],'static':[r['static'] for r in validation]}
        if fits:
            for fit in fits['variants']:
                method=fit['variant']
                records=read(root/'models'/method/'validation_choices.json')
                lookup={r['path']:r['selected'] for r in records}
                choices[method]=[lookup[r['path']] for r in validation]
                methods.append(method)
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained')
        for j,(ax,field,title) in enumerate(zip(axes,[0,1],['Paired task utility','Paired success outcome'])):
            for m,method in enumerate(methods):
                baseline=[r['y'][r['original'],field] for r in validation]
                delta=[r['y'][a,field]-base for r,a,base in zip(validation,choices[method],baseline)]
                values=[np.mean([value for r,value in zip(validation,delta) if r['map_group']==group])
                    for group in sorted({r['map_group'] for r in validation})]
                ax.scatter(np.full(len(values),m)+np.linspace(-.1,.1,len(values)),values,
                    s=18,color=colors[m],marker=['o','s','^','D','v'][m],alpha=.8)
                ax.plot([m-.22,m+.22],[np.mean(values)]*2,color='black',lw=1.4)
            ax.axhline(0,color='#999999',lw=.7,ls=':')
            ax.set_xticks(np.arange(len(methods)),[NAMES[m] for m in methods],rotation=30,ha='right')
            ax.set_ylabel('Difference from original choice')
            ax.set_title(title+' (map means)',fontsize=9)
        export(fig,'02_validation_decisions',gray)

        if fits:
            fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),layout='constrained')
            for m,fit in enumerate(fits['variants']):
                import csv
                with (root/'models'/fit['variant']/'learning_curve.csv').open(encoding='utf-8') as stream:
                    curve=list(csv.DictReader(stream))
                axes[0].plot([int(c['epoch']) for c in curve],[float(c['map_utility_delta_vs_original']) for c in curve],
                    color=colors[m],ls=['-','--',':'][m],label=NAMES[fit['variant']])
            axes[0].axhline(0,color='#999999',lw=.7,ls=':')
            axes[0].set(xlabel='Epoch',ylabel='Validation map-mean utility gain')
            axes[0].legend(frameon=False,fontsize=7)
            records=read(root/'models/joint_value/validation_choices.json')
            for i,r in enumerate(records):
                y=np.asarray(r['targets'])
                target=y[:,0]-y[r['original'],0]
                axes[1].scatter(target,r['scores'],color=colors[0],s=8,alpha=.4,
                    label='Heldout-map candidates' if i==0 else None)
            lim=np.max(np.abs([*axes[1].get_xlim(),*axes[1].get_ylim()]))
            axes[1].plot([-lim,lim],[-lim,lim],color='#777777',ls='--',lw=.8,label='Ideal')
            axes[1].set(xlabel='Observed paired utility',ylabel='Predicted paired utility')
            axes[1].legend(frameon=False,fontsize=7)
            export(fig,'03_learning_and_predictions',gray)

        if fits and args.coverage_dataset:
            from sklearn.metrics import (roc_curve,precision_recall_curve,
                roc_auc_score,average_precision_score)
            target=np.concatenate([r['future_y'][:,:,2].reshape(-1) for r in validation])
            fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
            for m,fit in enumerate(fits['variants']):
                records=read(root/'models'/fit['variant']/'validation_choices.json')
                by_path={r['path']:np.asarray(r['heads'])[:,1] for r in records}
                prediction=np.concatenate([np.broadcast_to(by_path[r['path']],
                    r['future_y'][:,:,2].shape).reshape(-1) for r in validation])
                if len(np.unique(target))==2:
                    fpr,tpr,_=roc_curve(target,prediction)
                    precision,recall,_=precision_recall_curve(target,prediction)
                    axes[0].step(fpr,tpr,where='post',color=colors[m],ls=['-','--',':'][m],
                        label=f'{NAMES[fit["variant"]]} (AUC {roc_auc_score(target,prediction):.3f})')
                    axes[1].step(recall[::-1],precision[::-1],where='post',color=colors[m],
                        ls=['-','--',':'][m],
                        label=f'{NAMES[fit["variant"]]} (AP {average_precision_score(target,prediction):.3f})')
            axes[0].plot([0,1],[0,1],color='#999999',ls=':',lw=.7)
            axes[1].axhline(target.mean(),color='#999999',ls=':',lw=.7,label='Contact prevalence')
            axes[0].set(xlabel='False positive rate',ylabel='Contact recall',xlim=(0,1),ylim=(0,1.04))
            axes[1].set(xlabel='Contact recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.04))
            for ax in axes:
                ax.legend(frameon=False,fontsize=7,loc='lower right')
            fig.suptitle(f'Validation contact labels: {int(target.sum())}/{len(target)} outcomes; '
                f'{len({r["map_group"] for r in validation})} maps',fontsize=9)
            export(fig,'05_contact_prediction',gray)

        # Post hoc illustration only: maximum expected success gain, then
        # chronological identity. This choice never changes fitting or policy.
        candidates=[]
        for r in data:
            baseline=r['y'][r['original']]
            for a,y in enumerate(r['y']):
                if y[1]>baseline[1]:
                    candidates.append((float(y[1]-baseline[1]),float(y[0]-baseline[0]),r,a))
        if candidates:
            candidates.sort(key=lambda x:(-x[0],-x[1],x[2]['case_id'],x[2]['profile'],x[2]['tick'],x[3]))
            _,_,r,a=candidates[0]
            raw=read(r['path'])
            chosen_future=next(f for f in raw['futures']
                if f['outcomes'][a]['success'] and not f['outcomes'][r['original']]['success'])
            traces=[trace(chosen_future['outcomes'][i]) for i in [r['original'],a]]
            fig,axes=plt.subplots(1,3,figsize=(9.1,3.1),layout='constrained')
            polygons,start,goal,_=scene(r['map_group']%3,r['map_group'])
            for poly in polygons:
                axes[0].add_patch(Polygon(poly,facecolor='#DDDDDD',edgecolor='#AAAAAA',lw=.5))
            for k,records in enumerate(traces):
                states=np.asarray([rec['state'] for rec in records]+[records[-1]['state_after']])
                times=np.r_[[rec['t'] for rec in records],records[-1]['t']+.1]
                axes[0].plot(states[:,0],states[:,1],color=colors[k],ls=['-','--'][k],
                    label=['Original','Alternative'][k],lw=1.3)
                axes[1].plot(times,states[:,3],color=colors[k],ls=['-','--'][k],lw=1.1)
                controls=np.asarray([rec['physical_input'] for rec in records])
                axes[2].step(times[:-1],controls[:,0],where='post',color=colors[k],ls=['-','--'][k],lw=1.)
            axes[0].scatter(*goal,marker='*',color='black',s=50)
            axes[0].set(xlabel='x (m)',ylabel='y (m)',aspect='equal')
            axes[0].legend(frameon=False,fontsize=7)
            axes[1].set(xlabel='Time (s)',ylabel='Speed (m/s)')
            axes[2].set(xlabel='Time (s)',ylabel='Acceleration (m/s²)')
            for ax in axes[1:]:
                ax.axvline(r['tick']*.1,color='#999999',ls=':',lw=.8)
            fig.suptitle(f'Offline branch illustration: {r["case_id"]}, {r["profile"]}, decision {r["tick"]*.1:.1f} s',fontsize=9)
            export(fig,'04_actual_branch_case',gray)
            if not gray:
                save(output/'case_definition.json',dict(group=r['path'],candidate=a,future=chosen_future['index'],
                    illustration_selected_after_outcomes=True,not_online_policy=True))
    save(output/'manifest.json',dict(files=files,source=__file__,source_sha256=sha(__file__),
        unsmoothed=True,uncertainty_scope='individual map means, no independent test confidence claim',
        grayscale_variants=True,minimum_text_pt=7,coverage_dataset=args.coverage_dataset,
        config=args.config,config_sha256=sha(args.config) if args.config else None,
        dataset_membership_sha256=sha(root/'analysis/dataset_membership.json')
            if (root/'analysis/dataset_membership.json').exists() else None,
        splits={s:dict(states=sum(r['split']==s for r in data),
            maps=len({r['map_group'] for r in data if r['split']==s})) for s in ['training','validation']}))
    print(dict(files=len(files),output=output.as_posix()),flush=True)


if __name__=='__main__':
    main()
