"""Export full-development figures directly from immutable rows and traces."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'figures/development_plain500k')
    parser.add_argument('--case', default='f2_511_target')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from src.unstructured_v1.geometry import circle_rectangle_gap
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8,
        'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
        'axes.spines.right': False})
    source = ROOT/'analysis/development_plain500k'
    summary = {r['method']: r for r in read(source/'summary.json') if r['profile'] == 'all'}
    paired = read(source/'paired_vs_frozen.json')
    names = ['sac_no_safety', 'sac_visible_cbf', 'sac_naive_occlusion', 'sac_backup_cbf',
             'nonlearning_reference', 'frozen_sac', 'plain_residual_500k']
    labels = ['No layer', 'Visible CBF', 'Naive layer', 'Backup CBF',
              'Planner + 3E', 'Frozen + 3E', 'Plain 500k + 3E']
    for gray in [False, True]:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout='constrained',
                                 gridspec_kw={'width_ratios': [1.65, 1]})
        bottom = np.zeros(len(names))
        colors = ['#009E73', '#D55E00', '#E69F00', '.8'] if not gray else ['.85', '.25', '.6', '.97']
        for key, label, color, hatch in zip(['success', 'geometric_contact', 'timeout', 'other'],
                ['Success', 'Contact', 'Timeout', 'Conservative flag'], colors, ['', '///', '...', 'xx']):
            values = np.array([(summary[n]['conservative_collision_flags']-summary[n]['geometric_contact'])
                if key == 'other' else summary[n][key] for n in names])
            axes[0].barh(np.arange(len(names)), 100*values/226, left=bottom, color=color,
                         hatch=hatch, edgecolor='.3', lw=.35, height=.68, label=label)
            if key == 'success':
                for j, count in enumerate(values):
                    axes[0].text(100*count/226+.5, j, str(count), va='center', fontsize=7)
            bottom += 100*values/226
        assert np.max(abs(bottom-100)) < 1e-8
        axes[0].set_yticks(np.arange(len(names)), labels)
        axes[0].invert_yaxis()
        axes[0].set(xlim=(0, 100), xlabel='Episode outcome (%)', title='a  Full development set: 226 paired conditions')
        axes[0].legend(loc='upper center', bbox_to_anchor=(.4, -.17), ncol=2, fontsize=7, frameon=False)
        subset = ['sac_backup_cbf', 'nonlearning_reference', 'plain_residual_500k']
        gained = [len(paired[n]['gained_success']) for n in subset]
        lost = [-len(paired[n]['lost_success']) for n in subset]
        axes[1].barh(np.arange(3), gained, color='#0072B2' if not gray else '.3', label='Gained')
        axes[1].barh(np.arange(3), lost, color='#E69F00' if not gray else '.7', hatch='//', label='Lost')
        axes[1].axvline(0, color='.25', lw=.6)
        axes[1].set_yticks(np.arange(3), ['Backup CBF', 'Planner', 'Plain 500k'])
        axes[1].invert_yaxis()
        axes[1].set(xlabel='Changed success outcomes (count)', title='b  Paired changes vs frozen SAC')
        axes[1].legend(frameon=False, fontsize=7, loc='lower left')
        fig.suptitle('Historical development: 66 map groups; two common latency profiles', fontsize=9)
        for extension in (['png'] if gray else ['png', 'pdf', 'svg']):
            fig.savefig(args.output/f'development_outcomes{("_grayscale" if gray else "")}.{extension}', dpi=600, facecolor='white')
        plt.close(fig)

    runs = [ROOT/'evaluation/development_layers_v3_cached', ROOT/'evaluation/plain500k_development']
    rows = [read(f) for run in runs for f in run.glob('*/rows/*.json')]
    selected = [next(r for r in rows if r['method'] == method and r['case_id'] == args.case
                     and r['profile'] == 'trace_frozen') for method in ['frozen_sac', 'plain_residual_500k']]
    event = read(Path(selected[0]['trace']).parent.parent/'events'/f'{args.case}_frozen_sac.json')
    cfg = read(ROOT/'evaluation/plain500k_development/config.json')
    trace_sources = {}
    for gray in [False, True]:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), layout='constrained')
        a, b, c, d = axes.flat
        for polygon in event['polygons']:
            a.add_patch(Polygon(polygon, facecolor='.91', edgecolor='.6', lw=.5))
        for row, label, style, color in zip(selected, ['Frozen SAC', 'Plain residual 500k'], ['-', '--'],
                ['#0072B2', '#D55E00'] if not gray else ['.2', '.6']):
            file = Path(row['trace'])
            trace_sources[file.as_posix()] = sha(file)
            with gzip.open(file, 'rt', encoding='utf-8') as stream:
                records = [json.loads(z) for z in stream]
            x = np.array([r['state_after'] for r in records])
            t = np.array([r['t']+.1 for r in records])
            target = np.array([r['actuation_segments'][-1]['target_evaluator'] for r in records])
            a.plot(x[:, 0], x[:, 1], style, color=color, lw=1.3, label=label)
            a.scatter(*x[-1, :2], marker='x' if row['geometric_contact'] else 's', color=color, s=22)
            a.plot(target[:, 0], target[:, 1], ':', color=color, lw=.8)
            b.plot(t, x[:, 3], style, color=color, lw=1.2, label=label)
            gap = [circle_rectangle_gap(xx, tt, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
                   for xx, tt in zip(x, target)]
            c.plot(t, gap, style, color=color, lw=1.2)
            finite = np.array([r['timing']['selected_finite'] for r in records])
            d.step(t, finite.astype(float)+(0.03 if style == '--' else 0), where='post',
                   color=color, ls=style, lw=1.1)
            detection = next((r['t'] for r in records if r['detected_ever']), None)
            if detection is not None:
                for axis in [b, c, d]:
                    axis.axvline(detection, color=color, ls=':', lw=.65)
        a.scatter(*event['goal'], marker='*', color='.15', s=35, label='Goal')
        a.set(xlim=(0, cfg['world'][0]), ylim=(0, cfg['world'][1]), aspect='equal',
              xlabel='x (m)', ylabel='y (m)', title=f'a  {args.case}, shared target and latency')
        a.legend(frameon=False, fontsize=7, loc='upper left')
        b.set(xlabel='Time (s)', ylabel='Ego speed (m/s)', title='b  Vehicle speed and first detection')
        b.legend(frameon=False, fontsize=7)
        c.axhline(0, color='.25', lw=.7)
        c.set(xlabel='Time (s)', ylabel='Sampled body-to-target gap (m)', title='c  Physical-boundary samples')
        d.set(xlabel='Time (s)', ylabel='Finite window available', yticks=[0, 1], ylim=(-.1, 1.2),
              title='d  Finite checks; dotted lines: detection')
        for extension in (['png'] if gray else ['png', 'pdf', 'svg']):
            name=f"case{args.case.split('_')[1]}_frozen_plain500k"
            fig.savefig(args.output/f'{name}{("_grayscale" if gray else "")}.{extension}',
                        dpi=600, facecolor='white')
        plt.close(fig)
    save(args.output/f'receipt_{args.case}.json', dict(summary_sha256=sha(source/'summary.json'),
        paired_sha256=sha(source/'paired_vs_frozen.json'), trace_sources=trace_sources,
        full_development_episodes_per_method=226, map_groups=66, independent_test=False,
        no_smoothing=True, trajectory_gap='physical-boundary samples; contact labels use separate dense audit',
        source_counts_unchanged=True))
    print(args.output.as_posix())


if __name__ == '__main__':
    main()
