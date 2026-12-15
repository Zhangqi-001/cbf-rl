"""Source-backed, unsmoothed diagnostics for conditional sampled futures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

from .common import read, save, sha, csv_write
from .remainder_release_plots import trace as load_trace
from .scenes import scene, geometry_sha


NAMES = {'temporal_distribution':'Temporal + futures', 'no_temporal':'Current inputs + futures',
    'single_future':'Temporal + one future'}


def style(gray=False):
    plt.rcParams.update({'font.size':8, 'axes.labelsize':8, 'legend.fontsize':7,
        'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.7,
        'xtick.major.width':.6, 'ytick.major.width':.6, 'pdf.fonttype':42,
        'ps.fonttype':42, 'font.family':'DejaVu Sans', 'savefig.bbox':'tight'})
    return ['.15','.5','.72'] if gray else ['#0072B2','#D55E00','#009E73']


def finish(fig, root, stem, gray):
    suffix = '_gray' if gray else ''
    fig.savefig(root/f'{stem}{suffix}.png', dpi=400)
    if not gray:
        fig.savefig(root/f'{stem}.pdf')
    plt.close(fig)


def predictions(fit, root, gray=False):
    colors = style(gray)
    data = np.load(fit/'dataset.npz')
    idx = data['valid']
    truth = (data['multi_utility'][idx,1:]-data['multi_utility'][idx,:1] > .05).ravel()
    fig, axes = plt.subplots(1,3,figsize=(9.0,2.65),layout='constrained')
    sources = []
    for color,(variant,label),ls in zip(colors,NAMES.items(),['-','--',':']):
        with open(fit/variant/'history.csv',encoding='utf-8') as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(r['epoch']) for r in history]
        loss = [float(r['proper_validation_loss']) for r in history]
        axes[0].plot(epochs,loss,color=color,ls=ls,lw=1.1,label=label)
        values = np.load(fit/variant/'validation_predictions.npz')['gain'][:,1:].ravel()
        if truth.any():
            precision, recall, _ = precision_recall_curve(truth,values)
            ap = average_precision_score(truth,values)
            axes[1].step(recall[::-1],precision[::-1],where='post',color=color,ls=ls,lw=1.1,
                label=f'{label}: {ap:.3f}')
        metrics = read(fit/variant/'validation.json')
        axes[2].scatter(data['multi_utility'][idx,1:].ravel()-np.repeat(data['multi_utility'][idx,0],4),
            values,s=11,facecolors='none',edgecolors=color,linewidths=.7,alpha=.8,label=label)
        for j,(target,prediction) in enumerate(zip(truth,values)):
            sources.append(dict(variant=variant,unit=j,benefit=bool(target),predicted_gain=float(prediction)))
    axes[0].set(xlabel='Epoch',ylabel='Map-balanced proper loss',title='A  Frozen selection objective')
    axes[1].axhline(float(truth.mean()),color='.6',ls=':',lw=.8,label=f'Prevalence: {truth.mean():.3f}')
    axes[1].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.03),
        title=f'B  Benefit ranking ({int(truth.sum())}/{len(truth)})')
    axes[2].axhline(0,color='.75',lw=.6)
    axes[2].axvline(0,color='.75',lw=.6)
    axes[2].plot([-2,2],[-2,2],color='.7',ls=':',lw=.8)
    axes[2].set(xlabel='Observed mean paired utility gain',ylabel='Predicted paired utility gain',
        title='C  Conditional-future mean')
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False,loc='upper right',fontsize=6.4)
    fig.supxlabel('Held-out development maps; correlated choices and future draws are not independent layouts.',fontsize=7)
    if not gray:
        csv_write(root/'benefit_ranking_source.csv',sources)
    finish(fig,root,'value_diagnostics',gray)


def selected_outcomes(analysis, root, gray=False):
    colors = style(gray)
    policies = read(analysis/'policy_summary.json')
    names = ['fixed_0','detected_release',*NAMES]
    labels = ['Release now','Detected rule',*NAMES.values()]
    selected = [next(r for r in policies if r['split']=='validation' and r['method']==name) for name in names]
    fig,axes = plt.subplots(1,2,figsize=(7.6,2.8),layout='constrained')
    y = np.arange(len(names))
    palette = ['.2','.5',*colors]
    for i,(r,color) in enumerate(zip(selected,palette)):
        axes[0].barh(i,100*r['group_weighted_success'],height=.55,color=color)
        axes[0].text(100*r['group_weighted_success']+1.0,i,
            f"{100*r['group_weighted_success']:.1f}%",va='center',fontsize=7)
        low,high = r['map_cluster_bootstrap95_low'],r['map_cluster_bootstrap95_high']
        mean = r['mean_map_paired_utility']
        axes[1].plot([low,high],[i,i],color=color,lw=1.4)
        axes[1].plot(mean,i,'o',ms=4,color=color)
    axes[0].set(yticks=y,yticklabels=labels,xlabel='Group-weighted success (%)',xlim=(0,108),
        title='A  Actually sampled continuations')
    axes[0].invert_yaxis()
    axes[1].axvline(0,color='.65',ls=':',lw=.8)
    axes[1].set(yticks=y,yticklabels=[],xlabel='Paired utility vs release now',
        title='B  Map-cluster descriptive 95% interval')
    axes[1].invert_yaxis()
    fig.supxlabel('One frozen choice per reference state; these are conditional continuations, not new full-start episodes.',fontsize=7)
    if not gray:
        csv_write(root/'validation_selection_source.csv',selected)
    finish(fig,root,'sampled_policy_outcomes',gray)


def illustration(analysis, root, gray=False):
    selected = read(analysis/'illustration_selection.json')
    if selected is None:
        return
    colors = style(gray)
    group = read(selected['source'])
    assert sha(selected['source']) == selected['source_sha256']
    layout, choice = group['map_group'],selected['choice']
    assert geometry_sha(layout%3,layout) == group['geometry_sha256']
    polygons,start,goal,spawn = scene(layout%3,layout)
    gains = np.array([f['outcomes'][choice]['utility']-f['outcomes'][0]['utility'] for f in group['futures']])
    future_indices = [int(gains.argmax()),int(gains.argmin())]
    fig,axes = plt.subplots(2,2,figsize=(7.6,5.5),layout='constrained')
    xy,speed,control,checks = axes.ravel()
    for polygon in polygons:
        xy.add_patch(Polygon(polygon,closed=True,facecolor='.94',edgecolor='.7',lw=.5))
    sources = []
    for color,future_index in zip(colors,future_indices):
        future = group['futures'][future_index]
        for candidate,ls,name in [(0,'--','release'),(choice,'-','retain')]:
            result = future['outcomes'][candidate]
            rows = load_trace(result['trace'])
            t = np.array([r['t'] for r in rows])
            states = np.asarray([r['state'] for r in rows]+[rows[-1]['state_after']])
            label = f'Future {future_index}, {name}'
            xy.plot(states[:,0],states[:,1],color=color,ls=ls,lw=1.15,label=label)
            xy.plot(*states[-1,:2],color=color,marker='X' if result['contact'] else 'o' if result['success'] else 's',ms=4)
            speed.plot(np.r_[t,t[-1]+.1],states[:,3],color=color,ls=ls,lw=1.05)
            control.step(t,[r['physical_input'][1] for r in rows],where='post',color=color,ls=ls,lw=1.)
            check = [2 if r['timing']['remaining_window_valid'] else 1 if r['timing']['selected_finite'] else 0 for r in rows]
            checks.step(t,check,where='post',color=color,ls=ls,lw=1.)
            if candidate == 0:
                targets = np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in rows])
                xy.plot(targets[:,0],targets[:,1],color=color,ls=':',lw=.65,alpha=.6)
            for r,k in zip(rows,check):
                sources.append(dict(future=future_index,choice=candidate,time_s=r['t'],
                    x_m=r['state'][0],y_m=r['state'][1],speed_m_s=r['state'][3],
                    curvature_per_m=r['physical_input'][1],next_command_check=k,
                    detected=r['detected_ever']))
    xy.plot(*goal,marker='*',color='.15',ms=7)
    xy.set(xlabel='x (m)',ylabel='y (m)',xlim=(0,22),ylim=(0,16),title='A  Paired trajectories')
    xy.set_aspect('equal',adjustable='box')
    xy.legend(frameon=False,fontsize=6.4)
    speed.set(xlabel='Time (s)',ylabel='Speed (m/s)',title='B  Actual speed')
    control.set(xlabel='Time (s)',ylabel='Actual curvature (1/m)',title='C  Applied control')
    checks.set(xlabel='Time (s)',ylabel='Next-command check',title='D  Finite checks',
        yticks=[0,1,2],yticklabels=['Unverified / prefix','Fresh full','Valid remainder'],ylim=(-.1,2.2))
    for ax in [speed,control,checks]:
        ax.axvline(group['probe_tick']*.1,color='.6',ls=':',lw=.6)
    fig.suptitle(f'Layout {layout}: the same lawful choice has opposite sampled gains',fontsize=10)
    fig.supxlabel('Dotted paths show offline target truth. All futures share the same lawful decision input.\n'
        'Example chosen after outcomes for illustration; finite checks do not imply persistent safety.',fontsize=7)
    if not gray:
        csv_write(root/'future_reversal_trajectory_source.csv',sources)
        save(root/'illustration_sources.json',dict(selection=selected,futures=future_indices,
            paired_gains=gains.tolist(),traces=[dict(future=f,choice=a,
                trace=group['futures'][f]['outcomes'][a]['trace'],
                sha256=group['futures'][f]['outcomes'][a]['trace_sha256'])
                for f in future_indices for a in [0,choice]]))
    finish(fig,root,'future_gain_reversal',gray)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fit', required=True)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    for gray in [False,True]:
        predictions(Path(args.fit),root,gray)
        selected_outcomes(Path(args.analysis),root,gray)
        illustration(Path(args.analysis),root,gray)
    save(root/'manifest.json',dict(files=[dict(path=str(p),sha256=sha(p))
        for p in sorted(root.iterdir()) if p.is_file()],dpi=400,pdf_fonttype=42,
        source_code=__file__,source_sha256=sha(__file__),smoothed_data=False))
    print(dict(output=str(root),png=len(list(root.glob('*.png'))),pdf=len(list(root.glob('*.pdf')))),flush=True)


if __name__ == '__main__':
    main()
