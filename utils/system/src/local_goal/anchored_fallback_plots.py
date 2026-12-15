"""Unsmoothed figures from frozen, actually executed conditional futures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

from .common import read, save, sha, csv_write


NAMES = dict(immediate='Release now', detected_rule='Detected rule', prior_effect='Prior effect model',
    prior_with_rule_default='Prior + rule default', paired_potential='Pairwise potential',
    anchored_hurdle='Anchored change model', paired_potential_no_queue='No queue fields',
    primary_without_task='No task at selection', fixed_3='Fixed 12 (post hoc)',
    training_selected_fixed='Train-selected fixed')
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']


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
    assert fit['state'] == analysis['state'] == 'completed'
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'axes.labelsize':8,
        'xtick.labelsize':7, 'ytick.labelsize':7, 'pdf.fonttype':42, 'ps.fonttype':42,
        'axes.spines.top':False, 'axes.spines.right':False})
    files, layout_checks = [], []

    def export(fig, name, gray):
        from matplotlib.text import Text
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        exclude = set()
        for ax in fig.axes:
            for axis in [ax.xaxis, ax.yaxis]:
                lo, hi = sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                    if tick.get_loc() < lo-1e-12 or tick.get_loc() > hi+1e-12:
                        exclude.update([tick.label1, tick.label2])
        outside = []
        for a in fig.findobj(Text):
            if not a.get_visible() or not a.get_text() or a in exclude:
                continue
            box = a.get_window_extent(renderer)
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                outside.append(a.get_text())
        assert not outside, outside
        for suffix in ['png', 'pdf']:
            path = root/f'{name}{"_gray" if gray else ""}.{suffix}'
            fig.savefig(path, dpi=400, facecolor='white')
            files.append(str(path))
        layout_checks.append(dict(name=name, gray=gray, text_outside=[]))
        plt.close(fig)

    selected = [r for r in analysis['summaries'] if r['split'] == 'development_evaluation' and r['method'] in NAMES]
    csv_write(root/'fresh_comparison_source.csv', selected)
    with (Path(args.diagnostics)/'action_diagnostics.csv').open(encoding='utf-8', newline='') as f:
        action_rows = list(csv.DictReader(f))
    for gray in [False, True]:
        palette = ['.1', '.45', '.7', '.85'] if gray else COLORS
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), layout='constrained',
                                 gridspec_kw={'width_ratios':[1, 1, 1.65]})
        for n, name in enumerate(['paired_potential', 'paired_potential_no_queue', 'anchored_hurdle']):
            with (Path(args.fit)/name/'history.csv').open(encoding='utf-8', newline='') as f:
                history = list(csv.DictReader(f))
            ax = axes[1] if name == 'anchored_hurdle' else axes[0]
            x = [int(r['epoch']) for r in history]
            y = [float(r['proper_validation_loss']) for r in history]
            ax.plot(x, y, color=palette[n], ls=['-', '--', '-.'][n], lw=1, label=NAMES[name])
            e = fit['variants'][name]['best_epoch']
            ax.plot(e, y[e-1], marker=['o', 's', '^'][n], color=palette[n], ms=4)
        axes[0].set(xlabel='Epoch', ylabel='Pairwise mean-difference loss')
        axes[1].set(xlabel='Epoch', ylabel='Proper event-change loss')
        axes[0].legend(frameon=False, fontsize=6.3, loc='upper left')
        axes[1].legend(frameon=False, fontsize=6.3)
        for n, r in enumerate(selected):
            mean = r['mean_map_utility_vs_detected']
            lo, hi = r['map_cluster95_vs_detected']
            color = '.2' if gray else '#D55E00' if r['method'] == 'paired_potential' else '#0072B2'
            axes[2].hlines(n, lo, hi, color=color, lw=1)
            axes[2].plot(mean, n, marker='s' if r['method'] == 'paired_potential' else 'o', color=color, ms=4)
        axes[2].axvline(0, ls=':', color='.6', lw=.8)
        axes[2].set_yticks(range(len(selected)), [NAMES[r['method']] for r in selected])
        axes[2].invert_yaxis()
        axes[2].set_xlabel('Paired utility versus detected rule')
        for name, ax in zip('ABC', axes):
            ax.set_title(name, loc='left', fontweight='bold')
        fig.supxlabel(f"Fresh development: {selected[0]['maps']} map clusters, {selected[0]['groups']} states, "
                      f"{selected[0]['conditional_continuations']} conditional futures; descriptive 95% intervals", fontsize=7)
        export(fig, 'learning_and_fresh_decisions', gray)

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), layout='constrained')
        for n, name in enumerate(fit['variants']):
            rows = [r for r in action_rows if r['split'] == 'development_evaluation' and r['method'] == name]
            y = np.asarray([float(r['mean_observed_gain']) > .05 for r in rows])
            score = np.asarray([float(r['predicted_gain']) for r in rows])
            precision, recall, _ = precision_recall_curve(y, score)
            ap = average_precision_score(y, score) if y.any() else 0.
            axes[0].step(recall, precision, where='post', lw=1, color=palette[n],
                         ls=['-', '--', '-.'][n], label=f'{NAMES[name]}: {ap:.3f}')
        axes[0].axhline(y.mean(), color='.6', ls=':', lw=.8)
        axes[0].set(xlabel='Recall of beneficial actions', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.03))
        axes[0].legend(frameon=False, fontsize=6.3)
        axes[0].set_title('A', loc='left', fontweight='bold')
        rows = [r for r in analysis['support'] if r['split'] == 'development_evaluation'][0]
        categories = ['Baseline times out\nin every future', 'All budgets time out\nin every future',
                      'Sampled safe\nbenefit exists']
        values = [rows['baseline_all_timeout_states'], rows['all_budget_all_timeout_states'], rows['hindsight_benefit_states']]
        bars = axes[1].bar(range(3), values, color=palette[:3], edgecolor='.2', linewidth=.5,
                           hatch='//' if gray else None)
        axes[1].bar_label(bars, fontsize=7, padding=2)
        axes[1].set_xticks(range(3), categories, fontsize=6.5)
        axes[1].set(ylabel='Actual decision states', ylim=(0, max(values)*1.2+1))
        axes[1].set_title('B', loc='left', fontweight='bold')
        fig.supxlabel(f"Action benefit: {int(y.sum())} positive / {int((~y).sum())} negative; "
                      'hindsight labels use sampled futures only', fontsize=7)
        export(fig, 'prediction_and_action_support', gray)

    # One case explains the failed direction; one shows a fresh sampled
    # alternative, selected only for illustration after outcomes are known.
    manifest = read(Path(args.analysis)/'group_manifest.json')
    cases = []
    prior = read(Path(args.analysis)/'previous_four_contact_cases.json')
    if prior:
        e = prior[0]
        cases.append(dict(source=manifest[e['group']]['source'], future=e['future'],
                          budgets=[0, 4], label='Prior failure: default-action correction'))
    missed = read(Path(args.diagnostics)/'missed_examples.json')
    if missed:
        e = missed[0]
        g = read(e['source_group'])
        future = next((f['future_index'] for f in g['futures'] if
            f['outcomes'][e['choice']]['success'] and not f['outcomes'][e['baseline']]['success']), 0)
        cases.append(dict(source=e['source_group'], future=future, budgets=[e['baseline'], e['choice']],
                          label='Fresh diagnostic: sampled alternative, not deployed'))
    save(root/'example_selection.json', dict(cases=cases, post_outcome_illustration_only=True))
    from .remainder_release_plots import trace
    for number, example in enumerate(cases, 1):
        g = read(example['source'])
        f = next(f for f in g['futures'] if f['future_index'] == example['future'])
        traces = []
        for budget in example['budgets']:
            outcome = f['outcomes'][budget]
            assert sha(outcome['trace']) == outcome['trace_sha256']
            traces.append((budget, outcome, trace(outcome['trace'])))
        csv_rows = []
        for gray in [False, True]:
            fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), layout='constrained')
            for n, (budget, outcome, records) in enumerate(traces):
                color = ['.1', '.6'][n] if gray else COLORS[n]
                ls = ['-', '--'][n]
                states = np.asarray([r['state'] for r in records]+[records[-1]['state_after']])
                t = np.asarray([r['t'] for r in records])
                category = np.asarray([2 if r['timing']['remaining_window_valid'] else
                    1 if r['timing']['selected_finite'] else 0 for r in records])
                result = 'success' if outcome['success'] else 'contact' if outcome['contact'] else 'timeout' if outcome['timeout'] else 'other'
                axes[0].plot(states[:, 0], states[:, 1], ls=ls, color=color, lw=1,
                             label=f'Budget {budget}: {result}')
                axes[0].plot(*states[-1, :2], marker='X' if outcome['contact'] else 'o', color=color, ms=4)
                axes[1].plot(np.r_[t, t[-1]+.1], states[:, 3], ls=ls, color=color, lw=1)
                axes[2].step(t, category, where='post', ls=ls, color=color, lw=1)
                if n == 0 and g['target_present_evaluator_only']:
                    target = np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in records])
                    axes[0].plot(target[:, 0], target[:, 1], ls=':', color='.5', lw=.8, label='Target (offline truth)')
                if not gray:
                    csv_rows.extend(dict(budget=budget, t=r['t'], x=r['state'][0], y=r['state'][1],
                        speed=r['state'][3], next_command_check=int(c)) for r, c in zip(records, category))
            axes[0].set(xlabel='x (m)', ylabel='y (m)')
            axes[0].set_aspect('equal', adjustable='datalim')
            axes[0].legend(frameon=False, fontsize=6.3)
            axes[1].set(xlabel='Time (s)', ylabel='Speed (m/s)')
            axes[2].set(xlabel='Time (s)', ylabel='Next-command finite check', yticks=[0, 1, 2],
                        yticklabels=['Prefix / unverified', 'Fresh full', 'Valid remainder'], ylim=(-.1, 2.1))
            for letter, ax in zip('ABC', axes):
                ax.set_title(letter, loc='left', fontweight='bold')
            fig.suptitle(f"{example['label']} | map {g['map_group']}, {g['profile']}, future {example['future']}", fontsize=8)
            export(fig, f'paired_case_{number}', gray)
        csv_write(root/f'paired_case_{number}_source.csv', csv_rows)
    save(root/'completed.json', dict(state='completed', files=files, layout_checks=layout_checks,
        source_sha256={__file__:sha(__file__)}, smoothing=False, actual_new_physical_intervals=0,
        new_optimizer_updates=0, independent_test=False))
    print(dict(state='completed', files=len(files)), flush=True)


if __name__ == '__main__':
    main()
