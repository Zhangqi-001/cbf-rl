"""Publication figures from frozen expanded-map results, without smoothing."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import read, save, sha, csv_write


NAMES = {'expanded_joint': 'Joint outcomes', 'effect_hurdle': 'Change model',
    'direct_effect': 'Direct effects', 'effect_no_temporal': 'No history',
    'effect_no_queue_metadata': 'No queue fields', 'immediate': 'Release now',
    'detected_release': 'Detected rule', 'frozen_prior': 'Frozen prior'}
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', required=True)
    p.add_argument('--analysis', required=True)
    p.add_argument('--diagnostics', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    fit = read(Path(args.fit)/'completed.json')
    analysis = read(Path(args.analysis)/'completed.json')
    diagnostics = read(Path(args.diagnostics)/'completed.json')
    assert all(r['state'] == 'completed' for r in [fit, analysis, diagnostics])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    files, bounds = [], []

    def export(fig, name, gray):
        fig.canvas.draw()
        from matplotlib.text import Text
        renderer = fig.canvas.get_renderer()
        excluded_tick_labels=set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]:
                lo,hi=sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                    if tick.get_loc()<lo-1e-12 or tick.get_loc()>hi+1e-12:
                        excluded_tick_labels.update([tick.label1,tick.label2])
        outside = []
        for a in fig.findobj(Text):
            if not a.get_visible() or not a.get_text() or a in excluded_tick_labels:
                continue
            b = a.get_window_extent(renderer)
            if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height:
                outside.append(a.get_text())
        assert not outside, outside
        bounds.append(dict(figure=name, grayscale=gray, text_outside_canvas=outside))
        for suffix in ['png', 'pdf']:
            target = root/f'{name}{"_gray" if gray else ""}.{suffix}'
            fig.savefig(target, dpi=400, facecolor='white')
            files.append(target.as_posix())
        plt.close(fig)

    policies = [r for r in analysis['policies'] if r['split'] == 'validation' and r['cohort'] == 'new_maps']
    csv_write(root/'new_map_policy_source.csv', policies)
    for gray in [False, True]:
        palette = ['.12','.35','.55','.7','.85'] if gray else COLORS
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), layout='constrained')
        for n, (method, result) in enumerate(fit['variants'].items()):
            with (Path(args.fit)/method/'history.csv').open(encoding='utf-8', newline='') as f:
                history = list(csv.DictReader(f))
            axes[0].plot([int(r['epoch']) for r in history],
                [float(r['proper_effect_validation_loss']) for r in history],
                color=palette[n], ls=['-', '--', '-.', ':', (0, (5, 2, 1, 2))][n],
                lw=1, label=NAMES[method])
            selected = next(r for r in history if int(r['epoch']) == result['best_epoch'])
            axes[0].plot(result['best_epoch'], float(selected['proper_effect_validation_loss']),
                marker=['o','s','^','D','v'][n], ms=4, color=palette[n])
        axes[0].set(xlabel='Training epoch', ylabel='Validation proper effect loss')
        axes[0].legend(frameon=False, fontsize=6.5, loc='best')
        for n, r in enumerate(policies):
            value, lo, hi = [r[k] for k in ['mean_map_paired_utility',
                'map_cluster_bootstrap95_low','map_cluster_bootstrap95_high']]
            axes[1].errorbar(value, n, xerr=[[value-lo], [hi-value]],
                fmt='s' if r['method'] == 'effect_hurdle' else 'o',
                color='black' if gray else '#D55E00' if r['method'] == 'effect_hurdle' else '#0072B2',
                ms=4, capsize=2, lw=1)
        axes[1].axvline(0, color='.6', ls='--', lw=.7)
        axes[1].set_yticks(range(len(policies)), [NAMES[r['method']] for r in policies])
        axes[1].invert_yaxis()
        axes[1].set_xlabel('Paired utility versus release now')
        for label, ax in zip('AB', axes):
            ax.set_title(label, loc='left', fontweight='bold', fontsize=10)
        fig.supxlabel('Saved conditional continuations; validation-map clusters; descriptive 95% intervals', fontsize=7)
        export(fig, 'learning_and_paired_effect', gray)

        selected = [r for r in diagnostics['cohort_metrics'] if r['split'] == 'validation'
            and r['cohort'] == 'new_maps' and r['method'] in fit['variants']]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout='constrained')
        x = np.arange(len(selected))
        for n, r in enumerate(selected):
            axes[0].scatter(n-.1, r['benefit']['auprc'] if r['benefit']['auprc'] is not None else np.nan,
                color=palette[n], marker='o', s=20)
            axes[0].scatter(n+.1, r['added_contact']['auprc'] if r['added_contact']['auprc'] is not None else np.nan,
                color=palette[n], marker='x', s=24)
        axes[0].plot([], [], 'o', color='.3', ms=4, label='Benefit')
        axes[0].plot([], [], 'x', color='.3', ms=4, label='Added contact')
        axes[0].set(ylabel='Action-level AUPRC', ylim=(0, 1.02))
        axes[0].legend(frameon=False, fontsize=7)
        bottom = np.zeros(len(selected))
        reasons = [('missed_both_risk_and_value', 'Risk + value'),
            ('missed_risk_only', 'Risk only'), ('missed_value_only', 'Value only'),
            ('missed_outscored', 'Outscored')]
        for n, (key, label) in enumerate(reasons):
            y = np.asarray([r[key] for r in selected])
            axes[1].bar(x, y, bottom=bottom, width=.6, label=label,
                color=palette[n], hatch=['', '//', 'xx', '..'][n],
                edgecolor='black' if gray else 'white', lw=.4)
            bottom += y
        axes[1].set_ylabel('Missed sampled beneficial actions')
        axes[1].legend(frameon=False, fontsize=6.5,loc='lower center',
            bbox_to_anchor=(.5,1.02),ncol=2)
        labels = [NAMES[r['method']].replace(' ', '\n', 1) for r in selected]
        for label, ax in zip('CD', axes):
            ax.set_xticks(x, labels, fontsize=6.4)
            ax.set_xlim(-.6, len(x)-.4)
            ax.set_title(label, loc='left', fontweight='bold', fontsize=10)
        fig.supxlabel('Missed-action bars: no added contact in sampled futures; fixed decision thresholds', fontsize=7)
        export(fig, 'prediction_and_missed_actions', gray)
    examples, seen_maps = [], set()
    for example in read(Path(args.diagnostics)/'primary_examples.json'):
        if example['map_group'] not in seen_maps:
            examples.append(example)
            seen_maps.add(example['map_group'])
    for example_index, example in enumerate(examples[:2]):
        from .remainder_release_plots import trace
        group = read(example['source_group'])
        future_index = int(np.argmax([abs(f['alternative']['utility']-f['immediate']['utility'])
            for f in example['futures']]))
        future = group['futures'][future_index]
        decisions = list(dict.fromkeys([0, example['selected'], example['choice']]))
        source_rows = []
        for gray in [False, True]:
            fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), layout='constrained')
            xy, speed, curvature, checks = axes.ravel()
            for n, choice in enumerate(decisions):
                outcome = future['outcomes'][choice]
                assert sha(outcome['trace']) == outcome['trace_sha256']
                records = trace(outcome['trace'])
                states = np.asarray([r['state'] for r in records]+[records[-1]['state_after']])
                t = np.asarray([r['t'] for r in records])
                inputs = np.asarray([r['physical_input'] for r in records])
                category = np.asarray([2 if r['timing']['remaining_window_valid'] else
                    1 if r['timing']['selected_finite'] else 0 for r in records])
                result = 'success' if outcome['success'] else 'contact' if outcome['contact'] else 'timeout' if outcome['timeout'] else 'other stop'
                label = f'Budget {choice}: {result}' + (' (selected)' if choice == example['selected'] else '')
                color, style = (['.1','.45','.7'][n] if gray else COLORS[n]), ['-', '--', '-.'][n]
                xy.plot(states[:,0], states[:,1], color=color, ls=style, lw=1, label=label)
                xy.plot(*states[-1,:2], marker='X' if outcome['contact'] else 'o', color=color, ms=4)
                speed.plot(np.r_[t,t[-1]+.1], states[:,3], color=color, ls=style, lw=1)
                curvature.step(t, inputs[:,1], where='post', color=color, ls=style, lw=1)
                checks.step(t, category, where='post', color=color, ls=style, lw=1)
                if n == 0 and group['target_present_evaluator_only']:
                    target = np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in records])
                    xy.plot(target[:,0], target[:,1], color='.6', ls=':', lw=.8, label='Target (offline truth)')
                if not gray:
                    source_rows.extend(dict(choice=choice,time_s=r['t'],x_m=r['state'][0],y_m=r['state'][1],
                        speed_m_s=r['state'][3],curvature_per_m=r['physical_input'][1],next_command_check=int(k))
                        for r,k in zip(records,category))
            xy.set(xlabel='x (m)', ylabel='y (m)')
            xy.set_aspect('equal', adjustable='datalim')
            xy.legend(frameon=False, fontsize=6)
            speed.set(xlabel='Time (s)', ylabel='Speed (m/s)')
            curvature.set(xlabel='Time (s)', ylabel='Actual curvature (1/m)')
            checks.set(xlabel='Time (s)', ylabel='Next-command check', yticks=[0,1,2],
                yticklabels=['Prefix / unverified','Fresh full','Valid remainder'], ylim=(-.1,2.1))
            for label, ax in zip('ABCD', axes.ravel()):
                ax.set_title(label, loc='left', fontweight='bold', fontsize=10)
            fig.suptitle(f'Layout {example["map_group"]}, {example["profile"]}, saved future {future_index}', fontsize=9)
            fig.supxlabel('Actual continuations from the same decision state. Full and remainder checks cover finite windows.', fontsize=7)
            export(fig, f'paired_example_{example_index+1}', gray)
        csv_write(root/f'paired_example_{example_index+1}_source.csv', source_rows)
    save(root/'completed.json', dict(state='completed', source=__file__,source_sha256=sha(__file__),
        fit_sha256=sha(Path(args.fit)/'completed.json'), files=files, layout_checks=bounds,
        smoothing=False, new_physical_intervals=0, new_optimizer_updates=0,
        independent_test=False))
    print(dict(state='completed', files=len(files)), flush=True)


if __name__ == '__main__':
    main()
