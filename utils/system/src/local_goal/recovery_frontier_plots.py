"""Raw sampled boundaries and paired traces, with no smoothing or new physics."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.text import Text
import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop_analysis import raw
from .scenes import scene


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--root',required=True)
    parser.add_argument('--analysis',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg,root,analysis,output=read(args.config),Path(args.root),Path(args.analysis),Path(args.output)
    result=read(analysis/'completed.json')
    assert result['state']=='completed'
    output.mkdir(parents=True,exist_ok=False)
    dt=read(cfg['base_config'])['dt']
    with (analysis/'boundary_summary.csv').open(encoding='utf-8',newline='') as f:
        boundaries=list(csv.DictReader(f))
    diagnostics=read(analysis/'branch_diagnostics.json')
    references=read(analysis/'reference_outcomes.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    files=[]

    def export(fig,name,gray):
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        ignored=set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]:
                lo,hi=sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                    if not lo-1e-12<=tick.get_loc()<=hi+1e-12:
                        ignored.update([tick.label1,tick.label2])
        for text in fig.findobj(Text):
            if text in ignored or not text.get_visible() or not text.get_text():
                continue
            box=text.get_window_extent(renderer)
            assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,text.get_text()
        for ext in ['png','pdf']:
            path=output/f'{name}{"_gray" if gray else ""}.{ext}'
            fig.savefig(path,dpi=400,facecolor='white')
            files.append(path.as_posix())
        plt.close(fig)

    for gray in [False,True]:
        colors=['.1','.45','.7'] if gray else ['#333333','#0072B2','#D55E00']
        fig,axes=plt.subplots(2,3,figsize=(10.4,5.8),layout='constrained')
        for index,(ax,definition) in enumerate(zip(axes.flat,cfg['jobs'])):
            values=[r for r in boundaries if r['case_id']==definition['case']['id'] and r['profile']==definition['profile']]
            times=np.array([float(r['t']) for r in values])
            for field,color,marker,shift in zip(['eligible_first_families','prefix_success','retain_success'],
                    colors,['o','^','s'],[-.07,0,.07]):
                counts=[int(r[field]) for r in values]
                ax.scatter(times+shift,counts,s=24,marker=marker,facecolors='white',edgecolors=color,lw=.9,zorder=3)
            detection=definition['lawful_detection_boundary_tick']
            if detection is not None:
                ax.axvline(detection*dt,color='.5',ls='--',lw=.7)
            ref=next(r for r in references if r['case_id']==definition['case']['id'])
            ax.set_title(f'{chr(65+index)}  {definition["case"]["id"].replace("mfuture_", "")} | reference: {ref["outcome"]}',
                loc='left',fontsize=8)
            ax.set(xlabel='Sampled decision boundary (s)',ylabel='Candidate count',
                xlim=(max(0,times.min()-.7),times.max()+.7),ylim=(-.35,14.6),yticks=[0,2,4,6,8,10,12,14])
            ax.grid(axis='y',color='.93',lw=.5,zorder=0)
        handles=[Line2D([],[],marker=m,color=c,mfc='white',lw=0,label=l)
            for m,c,l in zip(['o','^','s'],colors,['Eligible first families','Successful prefix branches','Successful retained branches'])]
        fig.legend(handles=handles,loc='outside upper center',ncol=3,frameon=False,fontsize=8)
        fig.supxlabel(f'{result["probe_states"]} postselected states, {result["actual_branch_rollouts"]} conditional rollouts; dashed lines: first cached detection.\nSymbols offset horizontally by at most 0.07 s for legibility; no curve interpolation.',fontsize=7)
        export(fig,'sampled_recovery_boundaries',gray)

    # Illustrative diagnostic selected after observing outcomes, never an online policy.
    case_id='mfuture_23032004_1'
    tick=45
    first=12
    example=[next(r for r in diagnostics if r['case_id']==case_id and r['tick']==tick and r['first']==first and r['mode']==m)
        for m in ['prefix','retain']]
    ref=next(r for r in references if r['case_id']==case_id)
    reference=raw(ref)
    series=[('Reference: contact',reference,ref)]
    for row in example:
        series.append((f'{row["mode"].capitalize()}: {row["outcome"]}',reference[:tick]+raw(row),row))
    definition=next(j for j in cfg['jobs'] if j['case']['id']==case_id)
    group=definition['case']['map_group']
    polygons,start,goal,spawn=scene(group%3,group)
    sources=[]
    for gray in [False,True]:
        colors=['.1','.45','.72'] if gray else ['#333333','#0072B2','#D55E00']
        fig,axes=plt.subplots(2,3,figsize=(10.4,5.7),layout='constrained')
        axes=axes.ravel()
        for polygon in polygons:
            axes[0].add_patch(Polygon(polygon,facecolor='.93',edgecolor='.75',lw=.5))
        axes[0].plot(*goal,marker='*',color='.25',ms=7)
        for index,(label,records,row) in enumerate(series):
            t=np.asarray([r['t'] for r in records])
            states=np.asarray([r['state'] for r in records]+[records[-1]['state_after']])
            tt=np.r_[t,t[-1]+dt]
            inputs=np.asarray([r['physical_input'] for r in records])
            frontier=np.array([r['timing'].get('recovery_frontier',{}).get('used',False) for r in records])
            scope=np.array([3 if new else 2 if r['timing']['selected_finite'] else 1 if r['timing']['remaining_window_valid'] else 0
                for new,r in zip(frontier,records)])
            ls=['--','-',':'][index]
            color=colors[index]
            axes[0].plot(states[:,0],states[:,1],color=color,ls=ls,lw=1.1,label=label)
            axes[0].plot(*states[-1,:2],marker='X' if row['contact'] else 'o',color=color,ms=4)
            axes[1].plot(tt,np.linalg.norm(states[:,:2]-goal,axis=1),color=color,ls=ls,lw=1)
            axes[2].plot(tt,states[:,3],color=color,ls=ls,lw=1)
            axes[3].step(t,inputs[:,0],where='post',color=color,ls=ls,lw=.9)
            axes[4].step(t,inputs[:,1],where='post',color=color,ls=ls,lw=.9)
            axes[5].step(t,scope,where='post',color=color,ls=ls,lw=.9)
            boundary=next((i+1 for i,r in enumerate(records) if r['detected_ever']),None)
            if boundary is not None:
                axes[2].plot(tt[boundary],states[boundary,3],marker='o',mfc='white',ms=4,color=color)
            if index==0:
                target=np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in records])
                axes[0].plot(target[:,0],target[:,1],color='.6',ls='-.',lw=.8,label='Reference target (offline)')
            if not gray:
                sources.extend(dict(series=label,t=float(r['t']),x=r['state'][0],y=r['state'][1],speed=r['state'][3],
                    acceleration=r['physical_input'][0],curvature=r['physical_input'][1],next_dispatch_scope=int(scope[i]),
                    detection_observed_at_interval_end=r['detected_ever']) for i,r in enumerate(records))
        axes[0].set(xlabel='x (m)',ylabel='y (m)')
        axes[0].set_aspect('equal',adjustable='datalim')
        axes[0].legend(frameon=False,fontsize=6.8,loc='best')
        for ax,ylabel in zip(axes[1:],['Goal distance (m)','Speed (m/s)','Acceleration (m/s²)','Curvature (1/m)','Next dispatch scope']):
            ax.set(xlabel='Time (s)',ylabel=ylabel)
            ax.axvline(tick*dt,color='.7',ls='--',lw=.6)
        axes[5].set(yticks=[0,1,2,3],yticklabels=['No full','Old remainder','Original full','New remainder'],ylim=(-.15,3.15))
        for letter,ax in zip('ABCDEF',axes):
            ax.set_title(letter,loc='left',fontweight='bold')
        fig.suptitle('Map 23032004, target present | arc 0.35 at lawful detection (4.5 s)',fontsize=9)
        fig.supxlabel('Observed diagnostic example. Circles: first cached detection. Dispatch scopes are finite checks, not perpetual certificates.',fontsize=7)
        export(fig,'detection_prefix_vs_retention',gray)
    csv_write(output/'detection_prefix_vs_retention_source.csv',sources)
    save(output/'completed.json',dict(state='completed',files=files,raw_source=analysis.as_posix(),
        smoothing=False,interpolation=False,new_simulation_intervals=0,new_optimizer_updates=0,
        independent_test=False,postselected_examples=True,
        source_sha256={__file__:sha(__file__)}))
    print(dict(state='completed',files=len(files)),flush=True)


if __name__=='__main__':
    main()
