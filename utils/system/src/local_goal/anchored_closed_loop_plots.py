"""Unsmoothed full-start outcomes and raw paired trajectory figures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.text import Text
import numpy as np

from .common import read,save,sha,csv_write
from .anchored_closed_loop_analysis import raw
from .scenes import scene


NAMES=dict(immediate='Release now',detected_rule='Detected rule',fixed_12='Fixed 12',
    prior_effect='Prior effect',prior_with_rule_default='Prior + rule default',anchored_hurdle='Anchored change model')
COLORS=['#0072B2','#D55E00','#009E73']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--evaluation',required=True)
    p.add_argument('--analysis',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    cfg,analysis,root=read(args.config),read(Path(args.analysis)/'completed.json'),Path(args.output)
    assert analysis['state']=='completed'
    root.mkdir(parents=True,exist_ok=False)
    rows=[read(p) for p in Path(args.evaluation).glob('*/*/rows/*.json')]
    index={(r['method'],r['case_id'],r['profile']):r for r in rows}
    dt=read(cfg['base_config'])['dt']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    files,layout_checks=[],[]

    def export(fig,name,gray):
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        exclude=set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]:
                lo,hi=sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                    if tick.get_loc()<lo-1e-12 or tick.get_loc()>hi+1e-12:
                        exclude.update([tick.label1,tick.label2])
        outside=[]
        for a in fig.findobj(Text):
            if not a.get_visible() or not a.get_text() or a in exclude:
                continue
            box=a.get_window_extent(renderer)
            if box.x0<0 or box.y0<0 or box.x1>fig.bbox.width or box.y1>fig.bbox.height:
                outside.append(a.get_text())
        assert not outside,outside
        for ext in ['png','pdf']:
            path=root/f'{name}{"_gray" if gray else ""}.{ext}'
            fig.savefig(path,dpi=400,facecolor='white')
            files.append(str(path))
        layout_checks.append(dict(name=name,gray=gray,text_outside=[]))
        plt.close(fig)

    stats=analysis['method_metrics']
    for gray in [False,True]:
        fig,axes=plt.subplots(1,3,figsize=(10.7,3.7),layout='constrained',
            gridspec_kw={'width_ratios':[1.3,1,1]})
        labels=[NAMES[r['method']] for r in stats]
        y=np.arange(len(stats))
        left=np.zeros(len(stats))
        colors=['.25','.55','.8','.96'] if gray else ['#0072B2','#D55E00','#CC79A7','#EEEEEE']
        for field,color,label,hatch in zip(['successes','contacts','timeouts','flags_only'],colors,
                ['Success','Contact','Timeout','Flag only'],['','///','...','xx']):
            values=[r[field] for r in stats]
            axes[0].barh(y,values,left=left,color=color,edgecolor='white',linewidth=.4,
                hatch=hatch,label=label,height=.7)
            left+=values
        assert all(left==108)
        for i,r in enumerate(stats):
            axes[0].text(109,i,f'{r["successes"]}/108',va='center',fontsize=6.8)
        axes[0].set(yticks=y,yticklabels=labels,xlim=(0,133),xlabel='Full-start episodes')
        axes[0].legend(frameon=False,ncol=2,fontsize=6.5,loc='upper center',bbox_to_anchor=(.52,1.02))
        axes[0].set_ylim(len(stats)-.4,-1.4)
        for i,r in enumerate(stats):
            if r['method']=='fixed_12':
                lo=hi=mean=0.
            else:
                c=next(v for v in analysis['contrasts'] if v['method']==r['method'] and v['comparator']=='fixed_12')
                lo,hi=c['descriptive_utility95']
                mean=c['map_mean_utility_difference']
            color='.15' if gray else COLORS[1] if r['method']=='anchored_hurdle' else COLORS[0]
            axes[1].hlines(i,lo,hi,color=color,lw=1)
            axes[1].plot(mean,i,marker='s' if r['method']=='anchored_hurdle' else 'o',color=color,ms=4)
            axes[2].barh(i,r['no_valid_backup_steps'],height=.6,color=color,
                hatch='///' if r['method']=='anchored_hurdle' else '')
        axes[1].axvline(0,color='.6',ls=':',lw=.8)
        axes[1].set(xlabel='Paired utility vs fixed 12',yticks=y,yticklabels=[],ylim=(len(stats)-.4,-1.4))
        axes[2].set(xlabel='No-valid-backup intervals\n(map-mean per episode)',yticks=y,yticklabels=[],ylim=(len(stats)-.4,-1.4))
        for letter,ax in zip('ABC',axes):
            ax.set_title(letter,loc='left',fontweight='bold')
        fig.supxlabel('Development only: 32 map clusters, 54 instances, 2 common delay profiles; descriptive 95% map intervals',fontsize=7)
        export(fig,'full_start_comparison',gray)
    examples=read(Path(args.analysis)/'plot_cases.json')
    with (Path(args.analysis)/'primary_paired_cases.csv').open(encoding='utf-8',newline='') as f:
        added=[r for r in csv.DictReader(f) if r['comparator']=='detected_rule' and r['contact_added']=='True']
    for row in sorted(added,key=lambda r:(r['case_id'],r['profile']))[:1]:
        if (row['case_id'],row['profile']) not in [(r['case_id'],r['profile']) for r in examples]:
            examples.append(dict(row,label='added_contact',map_group=int(row['map_group'])))
    csv_write(root/'comparison_source.csv',stats)
    for number,example in enumerate(examples,1):
        case_id,profile=example['case_id'],example['profile']
        methods=['detected_rule','fixed_12','anchored_hurdle']
        data=[(index[m,case_id,profile],raw(index[m,case_id,profile])) for m in methods]
        polygons,start,goal,spawn=scene(example['map_group']%3,example['map_group'])
        csv_rows=[]
        for gray in [False,True]:
            palette=['.15','.5','.75'] if gray else COLORS
            fig,axes=plt.subplots(2,3,figsize=(10.7,5.6),layout='constrained')
            ax=axes.ravel()
            for polygon in polygons:
                ax[0].add_patch(Polygon(polygon,facecolor='.93',edgecolor='.7',lw=.5))
            ax[0].plot(*goal,marker='*',ms=7,color='.2',label='Goal')
            for n,(row,records) in enumerate(data):
                t=np.asarray([r['t'] for r in records])
                states=np.asarray([r['state'] for r in records]+[records[-1]['state_after']])
                tt=np.r_[t,t[-1]+dt]
                u=np.asarray([r['physical_input'] for r in records])
                check=np.asarray([2 if r['timing']['remaining_window_valid'] else 1 if r['timing']['selected_finite'] else 0 for r in records])
                outcome='success' if row['success'] else 'contact' if row['geometric_contact'] else 'timeout' if row['timeout'] else 'flag'
                color,ls=palette[n],['--',':','-'][n]
                ax[0].plot(states[:,0],states[:,1],color=color,ls=ls,lw=1.1,label=f'{NAMES[row["method"]]}: {outcome}')
                ax[0].plot(*states[-1,:2],marker='X' if row['geometric_contact'] else 'o',color=color,ms=4)
                ax[1].plot(tt,np.linalg.norm(states[:,:2]-goal,axis=1),color=color,ls=ls,lw=1)
                ax[2].plot(tt,states[:,3],color=color,ls=ls,lw=1)
                ax[3].step(t,u[:,0],where='post',color=color,ls=ls,lw=.9)
                ax[4].step(t,u[:,1],where='post',color=color,ls=ls,lw=.9)
                ax[5].step(t,check,where='post',color=color,ls=ls,lw=1)
                detected=next((i for i,r in enumerate(records) if r['detected_ever']),None)
                if detected is not None:
                    ax[2].plot(t[detected],states[detected,3],marker='o',color=color,ms=4,mfc='white')
                choice=row['release_choice']
                if choice is not None:
                    i=choice['tick']
                    ax[2].plot(t[i],states[i,3],marker='D',color=color,ms=3.5)
                if n==0 and row['target_present']:
                    target=np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in records])
                    ax[0].plot(target[:,0],target[:,1],color='.45',ls='-.',lw=.8,label='Target (offline truth)')
                if not gray:
                    csv_rows.extend(dict(method=row['method'],t=r['t'],x=r['state'][0],y=r['state'][1],
                        speed=r['state'][3],acceleration=r['physical_input'][0],curvature=r['physical_input'][1],
                        lawful_detection=r['detected_ever'],next_dispatch_check=int(c),
                        choice_tick=None if choice is None else choice['tick']) for r,c in zip(records,check))
            ax[0].set(xlabel='x (m)',ylabel='y (m)')
            ax[0].set_aspect('equal',adjustable='datalim')
            ax[0].legend(frameon=False,fontsize=6.1,loc='best')
            for a,label in zip(ax[1:],['Goal distance (m)','Speed (m/s)','Acceleration (m/s²)','Curvature (1/m)','Next dispatch check']):
                a.set(xlabel='Time (s)',ylabel=label)
            ax[5].set(yticks=[0,1,2],yticklabels=['Prefix / no full','Fresh full','Valid remainder'],ylim=(-.1,2.1))
            for letter,a in zip('ABCDEF',ax):
                a.set_title(letter,loc='left',fontweight='bold')
            comparator=NAMES[example['comparator']]
            fig.suptitle(f"{example['label'].replace('_',' ').capitalize()} vs {comparator} | map {example['map_group']}, {profile}",fontsize=8)
            fig.supxlabel('Circles: lawful first detection. Diamonds: first release choice. Dispatch checks cover finite windows only.',fontsize=7)
            export(fig,f'full_start_case_{number}',gray)
        csv_write(root/f'full_start_case_{number}_source.csv',csv_rows)
    save(root/'completed.json',dict(state='completed',files=files,layout_checks=layout_checks,
        examples=examples,smoothing=False,new_simulation_intervals=0,new_optimizer_updates=0,
        independent_test=False,source_sha256={__file__:sha(__file__)}))
    print(dict(state='completed',files=len(files)),flush=True)


if __name__=='__main__':
    main()
