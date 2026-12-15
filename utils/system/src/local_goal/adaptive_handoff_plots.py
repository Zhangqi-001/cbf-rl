"""Unsmoothed conditional contrasts and actual handoff trajectory examples."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.text import Text
import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop_analysis import raw
from .scenes import scene


LABELS=dict(prefix='Fixed prefix',retain='Retain to expiry',adaptive_release='Adaptive release',adaptive_replan='Adaptive replan')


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
    with (analysis/'branch_summary.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    index={(r['case_id'],r['profile'],int(r['tick']),int(r['first']),r['mode']):r for r in rows}
    examples=[]
    main=[r for r in rows if r['mode']=='adaptive_replan']
    for name,test in [('new_success',lambda r,pp,rr:r['success']=='True' and pp['success']!='True' and rr['success']!='True'),
                      ('lost_retained_success',lambda r,pp,rr:r['success']!='True' and rr['success']=='True')]:
        eligible=[]
        for r in main:
            key=(r['case_id'],r['profile'],int(r['tick']),int(r['first']))
            pp,rr=index[*key,'prefix'],index[*key,'retain']
            if test(r,pp,rr):
                eligible.append(r)
        if eligible:
            chosen=min(eligible,key=lambda r:(r['case_id'],r['profile'],int(r['tick']),int(r['first'])))
            examples.append(dict(label=name,case_id=chosen['case_id'],profile=chosen['profile'],
                map_group=int(chosen['map_group']),tick=int(chosen['tick']),first=int(chosen['first']),name=chosen['name']))
    save(output/'plot_examples.json',examples)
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
        outside=[]
        for t in fig.findobj(Text):
            if t in ignored or not t.get_visible() or not t.get_text():
                continue
            box=t.get_window_extent(renderer)
            if box.x0<0 or box.y0<0 or box.x1>fig.bbox.width or box.y1>fig.bbox.height:
                outside.append(t.get_text())
        assert not outside,outside
        for ext in ['png','pdf']:
            path=output/f'{name}{"_gray" if gray else ""}.{ext}'
            fig.savefig(path,dpi=400,facecolor='white')
            files.append(path.as_posix())
        plt.close(fig)

    for gray in [False,True]:
        fig,axes=plt.subplots(1,2,figsize=(8.6,3.8),layout='constrained',gridspec_kw={'width_ratios':[1.6,1]})
        stats=result['mode_summary']
        y=np.arange(len(stats))
        left=np.zeros(len(stats))
        colors=['.2','.48','.76','.94'] if gray else ['#0072B2','#D55E00','#CC79A7','#EEEEEE']
        for field,color,label,hatch in zip(['success','contact','timeout','conservative_flag_only'],colors,
                ['Success','Contact','Timeout','Flag only'],['','///','...','xx']):
            values=np.asarray([r[field] for r in stats])
            axes[0].barh(y,values,left=left,color=color,edgecolor='white',linewidth=.4,hatch=hatch,label=label,height=.65)
            left+=values
        n=stats[0]['conditional_branches']
        assert all(left==n)
        for i,r in enumerate(stats):
            axes[0].text(n+1.5,i,f'{r["success"]}/{n}',va='center',fontsize=7)
        axes[0].set(yticks=y,yticklabels=[LABELS[r['mode']] for r in stats],
            xlim=(0,n*1.23),ylim=(len(stats)-.4,-1.2),xlabel='Conditional continuation count')
        axes[0].legend(frameon=False,fontsize=7,ncol=2,loc='upper center')
        colors=['.25','.65'] if gray else ['#0072B2','#D55E00']
        selected=[r for r in result['contrasts'] if r['comparator']=='prefix']
        for j,r in enumerate(selected):
            axes[1].barh(j-.12,r['success_gained'],height=.22,color=colors[0],label='Success gained' if j==0 else None)
            axes[1].barh(j+.12,-r['success_lost'],height=.22,color=colors[1],hatch='///',label='Success lost' if j==0 else None)
        axes[1].axvline(0,color='.65',lw=.7)
        axes[1].set(yticks=np.arange(len(selected)),yticklabels=[LABELS[r['mode']] for r in selected],
            xlabel='Paired count vs fixed prefix',ylim=(len(selected)-.4,-.8))
        axes[1].legend(frameon=False,fontsize=7,loc='upper center')
        axes[0].set_title('A  Observed outcomes',loc='left',fontweight='bold')
        axes[1].set_title('B  Success transfers',loc='left',fontweight='bold')
        fig.supxlabel(f'{result["initial_plans"]} saved plans at {result["initial_states"]} postselected states; fixed outcomes reused. These are conditional branches.',fontsize=7)
        export(fig,'adaptive_handoff_comparison',gray)

    dt=read(cfg['base_config'])['dt']
    for number,example in enumerate(examples,1):
        key=(example['case_id'],example['profile'],example['tick'],example['first'])
        definition=next(j for j in cfg['jobs'] if j['case']['id']==example['case_id'] and j['profile']==example['profile'])
        part='pilot_v1' if definition['part']=='pilot' else 'remainder_v1'
        reference=raw(read(root/part/example['case_id']/example['profile']/'reference_outcome.json'))
        data=[(mode,index[*key,mode],reference[:example['tick']]+raw(index[*key,mode])) for mode in ['prefix','retain','adaptive_replan']]
        polygons,_,goal,_=scene(example['map_group']%3,example['map_group'])
        csv_rows=[]
        for gray in [False,True]:
            palette=['.2','.5','.75'] if gray else ['#333333','#D55E00','#0072B2']
            fig,axes=plt.subplots(2,3,figsize=(10.4,5.7),layout='constrained')
            axes=axes.ravel()
            for polygon in polygons:
                axes[0].add_patch(Polygon(polygon,facecolor='.93',edgecolor='.75',lw=.5))
            axes[0].plot(*goal,marker='*',color='.25',ms=7)
            for i,(mode,row,records) in enumerate(data):
                t=np.asarray([r['t'] for r in records])
                states=np.asarray([r['state'] for r in records]+[records[-1]['state_after']])
                tt=np.r_[t,t[-1]+dt]
                u=np.asarray([r['physical_input'] for r in records])
                color=palette[i]
                ls=['--',':','-'][i]
                axes[0].plot(states[:,0],states[:,1],color=color,ls=ls,lw=1.1,label=f'{LABELS[mode]}: {row["outcome"]}')
                axes[0].plot(*states[-1,:2],marker='X' if row['contact']=='True' else 'o',color=color,ms=4)
                axes[1].plot(tt,np.linalg.norm(states[:,:2]-goal,axis=1),color=color,ls=ls,lw=1)
                axes[2].plot(tt,states[:,3],color=color,ls=ls,lw=1)
                axes[3].step(t,u[:,0],where='post',color=color,ls=ls,lw=.9)
                axes[4].step(t,u[:,1],where='post',color=color,ls=ls,lw=.9)
                scope=[]
                for r in records:
                    timing=r['timing']
                    new=timing.get('recovery_frontier',{}).get('used',False) or timing.get('adaptive_handoff',{}).get('used',False)
                    scope.append(3 if new else 2 if timing['selected_finite'] else 1 if timing['remaining_window_valid'] else 0)
                axes[5].step(t,scope,where='post',color=color,ls=ls,lw=.9)
                detected=next((k+1 for k,r in enumerate(records) if r['detected_ever']),None)
                if detected is not None:
                    axes[2].plot(tt[detected],states[detected,3],marker='o',mfc='white',ms=4,color=color)
                if mode=='adaptive_replan':
                    for r in records:
                        event=r['timing'].get('adaptive_handoff',{})
                        if event.get('new_plan') or event.get('original_release'):
                            axes[2].plot(r['t'],r['state'][3],marker='D' if event.get('new_plan') else 'v',color=color,ms=3)
                if i==0 and definition['case']['target_present']:
                    target=np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in records])
                    axes[0].plot(target[:,0],target[:,1],color='.6',ls='-.',lw=.8,label='Prefix target (offline)')
                if not gray:
                    csv_rows.extend(dict(mode=mode,t=r['t'],x=r['state'][0],y=r['state'][1],speed=r['state'][3],
                        acceleration=r['physical_input'][0],curvature=r['physical_input'][1],
                        next_dispatch_scope=scope[k]) for k,r in enumerate(records))
            axes[0].set(xlabel='x (m)',ylabel='y (m)')
            axes[0].set_aspect('equal',adjustable='datalim')
            axes[0].legend(frameon=False,fontsize=6.5,loc='best')
            for ax,ylabel in zip(axes[1:],['Goal distance (m)','Speed (m/s)','Acceleration (m/s²)','Curvature (1/m)','Next dispatch scope']):
                ax.set(xlabel='Time (s)',ylabel=ylabel)
                ax.axvline(example['tick']*dt,color='.75',ls='--',lw=.6)
            axes[5].set(yticks=[0,1,2,3],yticklabels=['No full','Old remainder','Original full','New remainder'],ylim=(-.15,3.15))
            for letter,ax in zip('ABCDEF',axes):
                ax.set_title(letter,loc='left',fontweight='bold')
            fig.suptitle(f'{example["label"].replace("_"," ").capitalize()} | map {example["map_group"]}, {example["name"]} at {example["tick"]*dt:.1f} s',fontsize=9)
            fig.supxlabel('Circles: first lawful detection boundary. Diamonds: new plan. Triangles: handback. All checks cover finite windows only.',fontsize=7)
            export(fig,f'adaptive_handoff_case_{number}',gray)
        csv_write(output/f'adaptive_handoff_case_{number}_source.csv',csv_rows)
    save(output/'completed.json',dict(state='completed',files=files,postselected_examples=examples,
        smoothing=False,new_simulation_intervals=0,new_optimizer_updates=0,independent_test=False,
        source_sha256={__file__:sha(__file__)}))
    print(dict(state='completed',files=len(files)),flush=True)


if __name__=='__main__':
    main()
