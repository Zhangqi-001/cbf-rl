"""Full-start outcomes and unsmoothed physical trajectories of selected cases."""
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


LABELS = dict(detected_rule='Detected rule', entry_prefix='Fixed prefix',
    entry_retain='Retain to expiry', adaptive_replan='Adaptive replan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg, analysis, output = read(args.config), Path(args.analysis), Path(args.output)
    result = read(analysis/'completed.json')
    output.mkdir(parents=True, exist_ok=False)
    with (analysis/'summary.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    index = {(r['case_id'], r['profile'], r['method']): r for r in rows}
    with (analysis/'paired_outcomes.csv').open(encoding='utf-8', newline='') as f:
        pairs = list(csv.DictReader(f))
    examples = []
    for label, field in [('new_success', 'success_gained'),
        ('added_contact', 'contact_added'), ('lost_success', 'success_lost')]:
        eligible = [r for r in pairs if r['comparator'] == 'detected_rule' and r[field] == 'True']
        eligible.sort(key=lambda r: (r['case_id'], r['profile']))
        for chosen in eligible:
            if not any(x['case_id'] == chosen['case_id'] and x['profile'] == chosen['profile'] for x in examples):
                examples.append(dict(label=label, case_id=chosen['case_id'], profile=chosen['profile'],
                    map_group=int(chosen['map_group'])))
                break
    if not examples:
        chosen = next(r for r in rows if r['method'] == 'adaptive_replan' and int(r['initial_plans']) > 0)
        examples.append(dict(label='actual_intervention', case_id=chosen['case_id'], profile=chosen['profile'],
            map_group=int(chosen['map_group'])))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False})
    files = []

    def export(fig, name, gray):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ignored = set()
        for ax in fig.axes:
            for axis in [ax.xaxis, ax.yaxis]:
                lo, hi = sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                    if not lo-1e-12 <= tick.get_loc() <= hi+1e-12:
                        ignored.update([tick.label1, tick.label2])
        outside = []
        for t in fig.findobj(Text):
            if t in ignored or not t.get_visible() or not t.get_text():
                continue
            box = t.get_window_extent(renderer)
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                outside.append(t.get_text())
        assert not outside, outside
        for ext in ['png', 'pdf']:
            target = output/f'{name}{"_gray" if gray else ""}.{ext}'
            fig.savefig(target, dpi=400, facecolor='white')
            files.append(target.as_posix())
        plt.close(fig)

    for gray in [False, True]:
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout='constrained',
            gridspec_kw={'width_ratios': [1.8, 1.2, 1.2]})
        stats = result['methods']
        left = np.zeros(len(stats))
        colors = ['.2', '.48', '.76', '.94'] if gray else ['#0072B2', '#D55E00', '#CC79A7', '#EEEEEE']
        for field, label, color, hatch in zip(['success', 'contact', 'timeout', 'conservative_flag_only'],
            ['Success', 'Contact', 'Timeout', 'Flag only'], colors, ['', '///', '...', 'xx']):
            values = np.asarray([r[field] for r in stats])
            axes[0].barh(np.arange(len(stats)), values, left=left, color=color, hatch=hatch,
                edgecolor='white', linewidth=.4, height=.65, label=label)
            left += values
        n = stats[0]['episodes']
        assert all(left == n)
        for i, r in enumerate(stats):
            axes[0].text(n+1, i, f'{r["success"]}/{n}', va='center', fontsize=7)
        axes[0].set(yticks=np.arange(len(stats)), yticklabels=[LABELS[r['method']] for r in stats],
            xlim=(0, n*1.25), ylim=(len(stats)-.4, -1.2), xlabel='Full-start episode count')
        axes[0].legend(frameon=False, fontsize=7, ncol=2, loc='upper center')
        palette = ['.25', '.65'] if gray else ['#0072B2', '#D55E00']
        for ax, gained, lost, label1, label2 in [
            (axes[1], 'success_gained', 'success_lost', 'Gained', 'Lost'),
            (axes[2], 'contacts_removed', 'contacts_added', 'Removed', 'Added')]:
            for i, contrast in enumerate(result['contrasts']):
                ax.barh(i-.12, contrast[gained], height=.22, color=palette[0], label=label1 if i == 0 else None)
                ax.barh(i+.12, -contrast[lost], height=.22, color=palette[1], hatch='///', label=label2 if i == 0 else None)
            ax.axvline(0, color='.6', lw=.7)
            ax.set(yticks=np.arange(3), yticklabels=[LABELS[c['comparator']] for c in result['contrasts']],
                ylim=(2.6, -.8), xlabel='Paired count')
            if not any(c[gained] or c[lost] for c in result['contrasts']):
                ax.set(xlim=(-1, 1), xticks=[-1, 0, 1])
                ax.text(.5, .18, f'0 contacts in all {result["episodes"]} episodes',
                    transform=ax.transAxes, ha='center', fontsize=7)
            ax.legend(frameon=False, fontsize=7, loc='upper center')
        for ax, title in zip(axes, ['A  Observed outcomes', 'B  Success transfers', 'C  Contact transfers']):
            ax.set_title(title, loc='left', fontweight='bold', fontsize=9)
        fig.supxlabel(f'{cfg["maps"]} new development maps, {cfg["distinct_instances"]} instances, two common delays. Adaptive replan versus each comparator.', fontsize=7)
        export(fig, 'adaptive_entry_comparison', gray)
    dt = read(cfg['base_config'])['dt']
    for number, example in enumerate(examples, 1):
        data = [(m, index[example['case_id'], example['profile'], m],
            raw(index[example['case_id'], example['profile'], m])) for m in cfg['methods']]
        polygons, _, goal, _ = scene(example['map_group'] % 3, example['map_group'])
        sources = []
        for gray in [False, True]:
            fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.8), layout='constrained')
            axes = axes.ravel()
            colors = ['.15', '.4', '.6', '.78'] if gray else ['#333333', '#E69F00', '#CC79A7', '#0072B2']
            for polygon in polygons:
                axes[0].add_patch(Polygon(polygon, facecolor='.93', edgecolor='.75', lw=.5))
            axes[0].plot(*goal, marker='*', color='.25', ms=7)
            for i, (method, row, records) in enumerate(data):
                t = np.asarray([r['t'] for r in records])
                tt = np.r_[t, t[-1]+dt]
                states = np.asarray([r['state'] for r in records]+[records[-1]['state_after']])
                u = np.asarray([r['physical_input'] for r in records])
                color, ls = colors[i], ['--', ':', '-.', '-'][i]
                kind = 'success' if row['success'] == 'True' else 'contact' if row['geometric_contact'] == 'True' else 'timeout' if row['timeout'] == 'True' else 'flag'
                axes[0].plot(states[:, 0], states[:, 1], color=color, ls=ls, lw=1,
                    label=f'{LABELS[method]}: {kind}')
                axes[0].plot(*states[-1, :2], color=color, marker='X' if kind == 'contact' else 'o', ms=4)
                axes[1].plot(tt, np.linalg.norm(states[:, :2]-goal, axis=1), color=color, ls=ls, lw=1)
                axes[2].plot(tt, states[:, 3], color=color, ls=ls, lw=1)
                axes[3].step(t, u[:, 0], where='post', color=color, ls=ls, lw=.9)
                axes[4].step(t, u[:, 1], where='post', color=color, ls=ls, lw=.9)
                scope = []
                for record in records:
                    timing = record['timing']
                    new = timing.get('adaptive_handoff', {}).get('used') or timing.get('recovery_frontier', {}).get('used')
                    scope.append(3 if new else 2 if timing['selected_finite'] else 1 if timing['remaining_window_valid'] else 0)
                axes[5].step(t, scope, where='post', color=color, ls=ls, lw=.9)
                detection = row['first_lawful_detection_tick']
                if detection:
                    k = int(detection)
                    axes[2].plot(tt[k], states[k, 3], marker='o', mfc='white', color=color, ms=4)
                if method == 'adaptive_replan':
                    for record in records:
                        e = record['timing']['adaptive_entry']
                        h = record['timing'].get('adaptive_handoff', {})
                        marker = 'D' if e['selected'] else 's' if h.get('new_plan') else 'v' if h.get('original_release') else None
                        if marker:
                            axes[2].plot(record['t'], record['state'][3], marker=marker, color=color, ms=3)
                if i == 0 and row['target_present'] == 'True':
                    target = np.asarray([r['actuation_segments'][0]['target_before_evaluator'] for r in records])
                    axes[0].plot(target[:, 0], target[:, 1], color='.65', ls='-.', lw=.7,
                        label='Baseline target (offline)')
                if not gray:
                    sources.extend(dict(method=method, tick=k, t=r['t'], x=r['state'][0], y=r['state'][1],
                        speed=r['state'][3], acceleration=u[k, 0], curvature=u[k, 1],
                        next_dispatch_scope=scope[k]) for k, r in enumerate(records))
            axes[0].set(xlabel='x (m)', ylabel='y (m)')
            axes[0].set_aspect('equal', adjustable='datalim')
            axes[0].legend(frameon=False, fontsize=6.3, loc='best')
            for ax, ylabel in zip(axes[1:], ['Goal distance (m)', 'Speed (m/s)',
                'Acceleration (m/s²)', 'Curvature (1/m)', 'Next dispatch scope']):
                ax.set(xlabel='Time (s)', ylabel=ylabel)
            axes[5].set(yticks=[0, 1, 2, 3], yticklabels=['No full', 'Old remainder', 'Original full', 'New remainder'],
                ylim=(-.15, 3.15))
            for letter, ax in zip('ABCDEF', axes):
                ax.set_title(letter, loc='left', fontweight='bold')
            fig.suptitle(f'{example["label"].replace("_", " ").capitalize()} | map {example["map_group"]}, {example["profile"]}', fontsize=9)
            fig.supxlabel('Circles: lawful detection. Diamonds: entry. Squares: replan. Triangles: handback. All checks are finite.', fontsize=7)
            export(fig, f'adaptive_entry_case_{number}', gray)
        csv_write(output/f'adaptive_entry_case_{number}_source.csv', sources)
    save(output/'completed.json', dict(state='completed', files=files, examples=examples,
        smoothing=False, text_bounds_checked=True, new_simulation_intervals=0,
        source_sha256={__file__:sha(__file__)}))
    print(dict(state='completed', figures=len(files), examples=examples), flush=True)


if __name__ == '__main__':
    main()
