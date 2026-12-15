"""Unsmoothed outcome comparisons and physical case trajectories."""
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
from .joint_recourse_analysis import load_rows
from .scenes import scene


LABELS = dict(detected_rule='Frozen rule', forced_entry='Forced entry',
              guarded_entry='Guarded entry', joint_choice='Joint choice')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.root)
    result = read(root/'analysis/completed.json')
    output = root/'figures_v2'
    output.mkdir(exist_ok=False)
    rows = load_rows(root/'development')
    index = {(r['case_id'], r['profile'], r['method']):r for r in rows}
    pairs = read(root/'analysis/paired_outcomes.json')
    examples = []
    for label, field in [('added_contact', 'contact_added'), ('gained_success', 'success_gained'),
                          ('lost_success', 'success_lost')]:
        eligible = sorted([p for p in pairs if p['comparator'] == 'detected_rule' and p[field]],
                          key=lambda p:(p['case_id'], p['profile']))
        if eligible:
            p = eligible[0]
            if not any((p['case_id'],p['profile']) == (e['case_id'],e['profile']) for e in examples):
                examples.append(dict(label=label, case_id=p['case_id'], profile=p['profile'],
                    map_group=p['map_group'], split='new_development'))
    if not examples:
        p = next((p for p in pairs if p['comparator']=='forced_entry' and p['success_gained']), None)
        if p is not None:
            examples.append(dict(label='restored_success', case_id=p['case_id'], profile=p['profile'],
                map_group=p['map_group'], split='new_development'))
    contact = next((r for r in rows if r['method']=='joint_choice' and r['geometric_contact']), None)
    if contact is not None and not any((e['case_id'],e['profile'])==(contact['case_id'],contact['profile']) for e in examples):
        examples.append(dict(label='stopped_contact',case_id=contact['case_id'],profile=contact['profile'],
            map_group=contact['map_group'],split='new_development'))
    examples.append(dict(label='seen_integration', case_id='mfuture_23034011_1',
        profile='trace_frozen', map_group=23034011, split='seen_integration'))
    index.update({(r['case_id'],r['profile'],r['method']):r for r in load_rows(root/'integration')})
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'axes.labelsize':8,
        'xtick.labelsize':7, 'ytick.labelsize':7, 'pdf.fonttype':42,
        'axes.spines.top':False, 'axes.spines.right':False})
    files = []

    def export(fig, name, gray):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ignored = set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]:
                lo, hi = sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                    if not lo-1e-12 <= tick.get_loc() <= hi+1e-12:
                        ignored.update([tick.label1,tick.label2])
        outside = []
        for t in fig.findobj(Text):
            if t not in ignored and t.get_visible() and t.get_text():
                b = t.get_window_extent(renderer)
                if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height:
                    outside.append(t.get_text())
        assert not outside, outside
        for ext in ['png','pdf']:
            target = output/f'{name}{"_gray" if gray else ""}.{ext}'
            fig.savefig(target, dpi=400, facecolor='white')
            files.append(str(target))
        plt.close(fig)

    for gray in [False, True]:
        fig, axes = plt.subplots(1,3,figsize=(10.2,3.5),layout='constrained',
                                gridspec_kw={'width_ratios':[1.65,1.2,1.2]})
        colors = ['.2','.47','.75','.94'] if gray else ['#0072B2','#D55E00','#CC79A7','#EEEEEE']
        stats = result['methods']
        left = np.zeros(len(stats))
        for field,label,color,hatch in zip(['success','contact','timeout','conservative_flag_only'],
                ['Success','Contact','Timeout','Flag only'],colors,['','///','...','xx']):
            values=np.array([r[field] for r in stats])
            axes[0].barh(range(len(stats)),values,left=left,color=color,hatch=hatch,
                         edgecolor='white',linewidth=.4,height=.65,label=label)
            left += values
        n=stats[0]['episodes']
        assert np.all(left==n)
        for i,r in enumerate(stats):
            axes[0].text(n+1,i,f'{r["success"]}/{n}',va='center',fontsize=7)
        axes[0].set(yticks=range(4),yticklabels=[LABELS[r['method']] for r in stats],
                    xlim=(0,n*1.24),ylim=(3.5,-1.15),xlabel='Full-start episode count')
        axes[0].legend(frameon=False,ncol=2,fontsize=7,loc='upper center')
        palette=['.25','.65'] if gray else ['#0072B2','#D55E00']
        for ax,positive,negative,labels in [
            (axes[1],'success_gained','success_lost',('Gained','Lost')),
            (axes[2],'contacts_removed','contacts_added',('Removed','Added'))]:
            for i,c in enumerate(result['contrasts']):
                ax.barh(i-.13,c[positive],height=.24,color=palette[0],label=labels[0] if i==0 else None)
                ax.barh(i+.13,-c[negative],height=.24,color=palette[1],hatch='///',label=labels[1] if i==0 else None)
            ax.axvline(0,color='.6',lw=.7)
            ax.set(yticks=range(3),yticklabels=[LABELS[c['comparator']] for c in result['contrasts']],
                   ylim=(2.6,-.85),xlabel='Paired episode count')
            if not any(c[positive] or c[negative] for c in result['contrasts']):
                ax.set(xlim=(-1,1),xticks=[-1,0,1])
                ax.text(.5,.12,'No paired change',transform=ax.transAxes,ha='center',fontsize=7)
            ax.legend(frameon=False,fontsize=7,loc='upper center')
        for ax,title in zip(axes,['A  Observed outcomes','B  Success transfers','C  Contact transfers']):
            ax.set_title(title,loc='left',fontweight='bold',fontsize=9)
        fig.supxlabel(f'{cfg["maps"]} development maps, {cfg["distinct_instances"]} instances, two matched delay profiles. Joint choice versus each comparator.',fontsize=7)
        export(fig,'joint_choice_comparison',gray)
    for number, example in enumerate(examples,1):
        data=[(m,index[example['case_id'],example['profile'],m],raw(index[example['case_id'],example['profile'],m])) for m in cfg['methods']]
        polygons,_,goal,_=scene(example['map_group']%3,example['map_group'])
        sources=[]
        for gray in [False, True]:
            fig, axes=plt.subplots(2,3,figsize=(10.6,6.1),layout='constrained')
            axes=axes.ravel()
            colors=['.42','.58','.68','.12'] if gray else ['#222222','#E69F00','#CC79A7','#0072B2']
            for polygon in polygons:
                axes[0].add_patch(Polygon(polygon,facecolor='.94',edgecolor='.75',lw=.5))
            axes[0].plot(*goal,marker='*',color='.2',ms=7)
            for j,(method,row,records) in enumerate(data):
                t=np.array([r['t'] for r in records])
                tt=np.r_[t,t[-1]+.1]
                states=np.array([r['state'] for r in records]+[records[-1]['state_after']])
                u=np.array([r['physical_input'] for r in records])
                color,ls=colors[j],['--',':','-.','-'][j]
                outcome='success' if row['success'] else 'contact' if row['geometric_contact'] else 'timeout' if row['timeout'] else 'flag'
                axes[0].plot(states[:,0],states[:,1],color=color,ls=ls,lw=1,label=f'{LABELS[method]}: {outcome}')
                axes[0].plot(*states[-1,:2],color=color,marker='X' if outcome=='contact' else 'o',ms=4)
                axes[1].plot(tt,np.linalg.norm(states[:,:2]-goal,axis=1),color=color,ls=ls,lw=1)
                axes[2].plot(tt,states[:,3],color=color,ls=ls,lw=1)
                axes[3].step(t,u[:,0],where='post',color=color,ls=ls,lw=.9)
                axes[4].step(t,u[:,1],where='post',color=color,ls=ls,lw=.9)
                scopes=[]
                for r in records:
                    timing=r['timing']
                    scopes.append(3 if timing.get('adaptive_handoff',{}).get('used') else
                                  2 if timing['selected_finite'] else 1 if timing['remaining_window_valid'] else 0)
                axes[5].step(t,scopes,where='post',color=color,ls=ls,lw=.9)
                detected=row['first_lawful_detection_tick']
                if detected is not None:
                    axes[2].plot(tt[detected],states[detected,3],marker='o',mfc='white',color=color,ms=4)
                if method=='joint_choice':
                    for r in records:
                        entry,handoff=r['timing']['adaptive_entry'],r['timing'].get('adaptive_handoff',{})
                        marker='D' if entry['selected'] else 's' if handoff.get('new_plan') else 'v' if handoff.get('original_release') else None
                        if marker:
                            axes[2].plot(r['t'],r['state'][3],marker=marker,color=color,ms=3)
                if not gray:
                    sources.extend(dict(method=method,tick=k,t=r['t'],x=r['state'][0],y=r['state'][1],
                        speed=r['state'][3],acceleration=u[k,0],curvature=u[k,1],next_dispatch_scope=scopes[k]) for k,r in enumerate(records))
            # Exogenous target trajectories are evaluator-only plot data.
            if data[0][1]['target_present']:
                targets=np.array([r['actuation_segments'][0]['target_before_evaluator'] for r in data[0][2]])
                axes[0].plot(targets[:,0],targets[:,1],color='.65',ls='-.',lw=.7,label='Target (offline)')
            axes[0].set(xlabel='x (m)',ylabel='y (m)')
            axes[0].set_aspect('equal',adjustable='datalim')
            axes[0].legend(frameon=False,fontsize=6.3,loc='best')
            for ax,ylabel in zip(axes[1:],['Goal distance (m)','Speed (m/s)',
                'Acceleration (m/s²)','Curvature (1/m)','Next dispatch scope']):
                ax.set(xlabel='Time (s)',ylabel=ylabel)
            axes[5].set(yticks=[0,1,2,3],yticklabels=['No full','Old remainder','Original full','New remainder'],ylim=(-.15,3.15))
            for letter,ax in zip('ABCDEF',axes):
                ax.set_title(letter,loc='left',fontweight='bold')
            fig.suptitle(f'{example["label"].replace("_"," ").capitalize()} | map {example["map_group"]}, {example["profile"]}',fontsize=9)
            fig.supxlabel('Circles: lawful detection. Diamonds: entry. Squares: replan. Triangles: handback. All checks are finite.',fontsize=7)
            export(fig,f'joint_choice_case_{number}',gray)
        csv_write(output/f'joint_choice_case_{number}_source.csv',sources)
    save(output/'completed.json',dict(state='completed',files=files,examples=examples,smoothing=False,
        text_bounds_checked=True,new_simulation_intervals=0,source_sha256={__file__:sha(__file__)}))
    print(dict(state='completed',figures=len(files),examples=examples),flush=True)


if __name__=='__main__':
    main()
