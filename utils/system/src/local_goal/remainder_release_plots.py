"""Two actual paired examples of useful and harmful retention durations."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from .common import read


def trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(s) for s in stream]


def draw(root, case, out, gray=False):
    p=root/'pilot_v2'/case/'trace_frozen'
    group=read(p/'group.json')
    reference=trace(p/'reference.jsonl.gz')
    tick=group['probe_tick']
    old=next(r for r in read('results/local_dynamic_parking_20261109/analysis_v1/rows.json')
        if r['case_id']==case and r['method']=='static_guard' and r['profile']=='trace_frozen')
    scene=read(Path(old['source_row']).parent.parent/'events'/f'{case}_frozen_sac.json')
    palette=['.15','.5','.7'] if gray else ['#0072B2','#D55E00','#009E73']
    fig,axes=plt.subplots(2,2,figsize=(7.5,5.3),layout='constrained')
    xy,speed,curve,status=axes.ravel()
    for poly in scene['polygons']:
        xy.add_patch(Polygon(poly,closed=True,facecolor='.93',edgecolor='.65',lw=.6))
    source=[]
    for choice,label,color,style in zip([0,3,4],['Release now','Up to 12 commands','Until original expiry'],palette,['--',':','-']):
        records=reference[:tick]+trace(p/f'choice_{choice}.jsonl.gz')
        row=group['outcomes'][choice]
        t=np.array([r['t'] for r in records])
        x=np.array([r['state'] for r in records]+[records[-1]['state_after']])
        xy.plot(x[:,0],x[:,1],ls=style,color=color,lw=1.25,label=label)
        xy.plot(*x[-1,:2],marker='X' if row['contact'] else 'o' if row['success'] else 's',ms=5,color=color)
        speed.plot(np.r_[t,t[-1]+.1],x[:,3],ls=style,color=color,lw=1.15)
        u=np.array([r['physical_input'] for r in records])
        curve.step(t,u[:,1],where='post',ls=style,color=color,lw=1.)
        category=np.array([2 if r['timing']['remaining_window_valid'] else 1 if r['timing']['selected_finite'] else 0 for r in records])
        status.step(t,category,where='post',ls=style,color=color,lw=1.)
        for r,k in zip(records,category):
            source.append(dict(method=label,time_s=r['t'],x_m=r['state'][0],y_m=r['state'][1],
                speed_m_s=r['state'][3],actual_curvature_per_m=r['physical_input'][1],next_command_check=int(k)))
    if old['target_present']:
        target=np.array([r['actuation_segments'][0]['target_before_evaluator'] for r in reference])
        xy.plot(target[:,0],target[:,1],color='.6',ls='-.',lw=.7,label='Target, release-now run')
    xy.plot(*scene['goal'],marker='*',ms=7,color='.25',linestyle='none',label='Goal')
    xy.set(xlim=(0,22),ylim=(0,16),xlabel='x (m)',ylabel='y (m)')
    xy.set_aspect('equal',adjustable='box')
    xy.legend(frameon=False,fontsize=6.4,loc='best')
    speed.set(xlabel='Time (s)',ylabel='Speed (m/s)',ylim=(-.04,2.05))
    curve.set(xlabel='Time (s)',ylabel='Actual curvature (1/m)')
    status.set(xlabel='Time (s)',ylabel='Next-command check',ylim=(-.15,2.2),
        yticks=[0,1,2],yticklabels=['Prefix / unverified','Fresh full','Valid remainder'])
    for ax in [speed,curve,status]:
        ax.axvline(tick*.1,color='.6',ls=':',lw=.6)
        ax.axvline(group['event']['original_end_tick']*.1,color='.6',ls='--',lw=.6)
    for letter,ax in zip('ABCD',axes.ravel()):
        ax.set_title(letter,loc='left',fontweight='bold',fontsize=10)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f"Layout {old['map_group']}: bounded backup release",fontsize=10)
    fig.supxlabel('Paired simulated continuations. Vertical lines: choice (dotted), original expiry (dashed).\n'
        'Target is shown only for offline diagnosis. Full and remainder checks cover finite windows.',fontsize=7)
    path=out/(case+('_gray' if gray else ''))
    fig.savefig(path.with_suffix('.png'),dpi=400)
    if not gray:
        fig.savefig(path.with_suffix('.pdf'))
        with path.with_suffix('.csv').open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(source[0]))
            writer.writeheader();writer.writerows(source)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    root,out=Path(args.root),Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42})
    for case in ['mfuture_23002001_1','mfuture_23002002_0']:
        draw(root,case,out)
        draw(root,case,out,gray=True)
    print(dict(output=str(out),color=2,grayscale=2),flush=True)


if __name__=='__main__':
    main()
