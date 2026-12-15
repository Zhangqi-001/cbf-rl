"""Show the single loss adjustment and two missed beneficial decisions."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from .common import read,save,sha,csv_write
from .conditional_fallback_fit import arrays
from .conditional_fallback_plots import style,finish
from .remainder_release_plots import trace as load_trace
from .scenes import scene,geometry_sha


def draw(root,data,output,gray=False):
    colors = style(gray)
    groups,_ = arrays(data)
    original = read(root/'fit_v1/temporal_distribution/validation.json')
    revised = read(root/'fit_gain_v1/temporal_distribution/validation.json')
    indices = np.load(root/'fit_v1/temporal_distribution/validation_predictions.npz')['indices'].tolist()
    oracle_choices = {}
    with open(root/'analysis_v1/contact_constrained_oracle_choices.csv',encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            oracle_choices[int(row['group'])] = int(row['choice'])
    cases = []
    with open(root/'decision_diagnosis_v1/beneficial_actions.csv',encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            group = int(row['group'])
            if group not in cases:
                cases.append(group)
    assert len(cases) == 2
    fig,axes = plt.subplots(2,2,figsize=(8.0,6.0),layout='constrained')
    for folder,label,color,ls in [('fit_v1','Original objective',colors[0],'-'),
            ('fit_gain_v1','Added utility contrasts',colors[1],'--')]:
        with open(root/folder/'temporal_distribution/history.csv',encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        axes[0,0].plot([int(r['epoch']) for r in rows],
            [float(r['proper_validation_loss']) for r in rows],color=color,ls=ls,lw=1.1,label=label)
    axes[0,0].set(xlabel='Epoch',ylabel='Same proper validation loss',title='A  One training-objective adjustment')
    axes[0,0].legend(frameon=False,fontsize=7)
    pol = [read(root/'analysis_v1/policy_summary.json'),read(root/'analysis_gain_v1/policy_summary.json')]
    summaries = [next(r for r in pol[0] if r['split']=='validation' and r['method']=='fixed_0'),
        next(r for r in pol[0] if r['split']=='validation' and r['method']=='temporal_distribution'),
        next(r for r in pol[1] if r['split']=='validation' and r['method']=='temporal_distribution')]
    bottom = np.zeros(3)
    for key,label,color in [('raw_success','Success',colors[0]),('raw_contact','Contact',colors[1]),
            ('raw_timeout','Timeout','.8')]:
        values = np.array([r[key] for r in summaries])
        axes[0,1].bar(np.arange(3),values,bottom=bottom,color=color,width=.55,label=label)
        for x,v,b in zip(np.arange(3),values,bottom):
            if v>1:
                axes[0,1].text(x,b+v/2,str(v),ha='center',va='center',fontsize=7,
                    color='white' if key=='raw_success' else 'black')
        bottom += values
    axes[0,1].set(xticks=[0,1,2],xticklabels=['Release','Original','Adjusted'],ylabel='Conditional continuations',
        ylim=(0,76),title='B  Frozen choices on the same 68 futures')
    axes[0,1].legend(frameon=False,loc='upper center',ncol=3,fontsize=6.5)
    source = []
    for ax,i,letter in zip(axes[1],cases,'CD'):
        group = groups[i]
        layout = group['map_group']
        assert geometry_sha(layout%3,layout)==group['geometry_sha256']
        polygons,start,goal,spawn = scene(layout%3,layout)
        for polygon in polygons:
            ax.add_patch(Polygon(polygon,closed=True,facecolor='.94',edgecolor='.7',lw=.5))
        learned = original['choices'][indices.index(i)]
        chosen = [(0,'Release = learned' if learned==0 else 'Release','--',colors[0])]
        if learned:
            chosen.append((learned,'Learned','-',colors[2]))
        chosen.append((oracle_choices[i],'Offline diagnostic choice',':',colors[1]))
        future = group['futures'][0]
        for choice,label,ls,color in chosen:
            r = future['outcomes'][choice]
            records = load_trace(r['trace'])
            states = np.asarray([row['state'] for row in records]+[records[-1]['state_after']])
            ax.plot(states[:,0],states[:,1],color=color,ls=ls,lw=1.15,label=label)
            ax.plot(*states[-1,:2],color=color,marker='X' if r['contact'] else 'o' if r['success'] else 's',ms=4)
            for row in records:
                source.append(dict(group=i,case_id=group['case_id'],profile=group['profile'],future=0,
                    role=label,choice=choice,time_s=row['t'],x_m=row['state'][0],y_m=row['state'][1],
                    speed_m_s=row['state'][3],actual_acceleration=row['physical_input'][0],
                    actual_curvature=row['physical_input'][1],detected=row['detected_ever']))
        if group['target_present_evaluator_only']:
            baseline = load_trace(future['outcomes'][0]['trace'])
            targets = np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in baseline])
            ax.plot(targets[:,0],targets[:,1],color='.6',ls='-.',lw=.6,label='Target (offline)')
        ax.plot(*goal,marker='*',ms=6,color='.2')
        ax.set(xlim=(0,22),ylim=(0,16),xlabel='x (m)',ylabel='y (m)',title=f'{letter}  Missed benefit: layout {layout}')
        ax.set_aspect('equal',adjustable='box')
        ax.legend(frameon=False,fontsize=6.1,loc='best')
    fig.supxlabel('Raw trajectories from the original sampled future. Offline diagnostic choices use labels, not an online policy.\n'
        'The loss adjustment uses the same inputs, initialization, map bootstrap and 600 updates.',fontsize=7)
    if not gray:
        csv_write(output/'missed_benefit_source.csv',source)
        save(output/'source_selection.json',dict(groups=cases,rule='the two validation groups with observed mean gain >.05',
            selected_after_outcomes_for_diagnosis=True,all_plot_inputs_are_actual_saved_trajectories=True,
            original_future_only_in_trajectory_panels=True))
    finish(fig,output,'objective_adjustment_and_missed_benefits',gray)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--data',nargs='+',required=True)
    p.add_argument('--output',required=True)
    a = p.parse_args()
    output = Path(a.output)
    output.mkdir(parents=True,exist_ok=False)
    for gray in [False,True]:
        draw(Path(a.root),a.data,output,gray)
    save(output/'manifest.json',dict(files=[dict(path=str(p),sha256=sha(p))
        for p in sorted(output.iterdir()) if p.is_file()],dpi=400,pdf_fonttype=42,
        source_code=__file__,source_sha256=sha(__file__),smoothed_data=False))
    print(dict(output=str(output),png=2,pdf=1),flush=True)


if __name__=='__main__':
    main()
