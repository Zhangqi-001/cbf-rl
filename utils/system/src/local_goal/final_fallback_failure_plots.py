"""Saved frozen-policy failure cases, selected by declared failure categories."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import numpy as np

from .common import read, save
from .route_option_analysis import raw_trace


def draw(root, case, profile, output, gray):
    methods = ['passive_baseline', 'detected_release', 'learned_release']
    labels = ['Release baseline', 'Detected-only rule', 'Learned release']
    rows = {method: read(next((root/'evaluation_v1'/method/profile/'rows').glob(f'{case}_*.json')))
        for method in methods}
    records = {method: raw_trace(row) for method, row in rows.items()}
    learned = rows['learned_release']
    scene = read(Path(learned['source_row']).parent.parent/'events'/f'{case}_frozen_sac.json')
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.3), layout='constrained')
    xy, speed, curve, status = axes.ravel()
    colors = ['.2', '.65', '.4'] if gray else ['#0072B2', '#009E73', '#D55E00']
    source = []
    for polygon in scene['polygons']:
        xy.add_patch(Polygon(polygon, closed=True, facecolor='.93', edgecolor='.65', lw=.6))
    for method, label, color, style in zip(methods, labels, colors, ['--', ':', '-']):
        trace = records[method]
        t = np.array([r['t'] for r in trace])
        states = np.array([r['state'] for r in trace]+[trace[-1]['state_after']])
        controls = np.array([r['physical_input'] for r in trace])
        check = np.array([2 if r['timing']['remaining_window_valid'] else
            1 if r['timing']['selected_finite'] else 0 for r in trace])
        xy.plot(states[:, 0], states[:, 1], ls=style, color=color, lw=1.2, label=label)
        xy.plot(*states[-1, :2], marker='X' if rows[method]['geometric_contact'] else
            'o' if rows[method]['success'] else 's', color=color, ms=5)
        speed.plot(np.r_[t, t[-1]+.1], states[:, 3], ls=style, color=color, lw=1.1)
        curve.step(t, controls[:, 1], where='post', ls=style, color=color, lw=1.)
        status.step(t, check, where='post', ls=style, color=color, lw=1.)
        for index, r in enumerate(trace):
            source.append(dict(method=method, time_s=r['t'], x_m=r['state'][0], y_m=r['state'][1],
                speed_m_s=r['state'][3], actual_curvature_per_m=r['physical_input'][1],
                next_command_check=int(check[index])))
    if learned['target_present']:
        target = np.array([r['actuation_segments'][0]['target_before_evaluator']
            for r in records['learned_release']])
        xy.plot(target[:, 0], target[:, 1], ls='-.', color='.6', lw=.7, label='Target, learned run')
    xy.plot(*scene['goal'], marker='*', color='.25', ms=7, ls='none', label='Goal')
    xy.set(xlim=(0, 22), ylim=(0, 16), xlabel='x (m)', ylabel='y (m)')
    xy.set_aspect('equal', adjustable='box')
    xy.legend(frameon=False, fontsize=6.4)
    speed.set(xlabel='Time (s)', ylabel='Speed (m/s)', ylim=(-.04, 2.05))
    curve.set(xlabel='Time (s)', ylabel='Actual curvature (1/m)')
    status.set(xlabel='Time (s)', ylabel='Next-command check', ylim=(-.15, 2.2),
        yticks=[0, 1, 2], yticklabels=['Prefix / unverified', 'Fresh full', 'Valid remainder'])
    event = learned['release_choice']
    first_detected = next((r['t']+.1 for r in records['passive_baseline'] if r['detected_ever']), None)
    for ax in [speed, curve, status]:
        if event:
            ax.axvline(event['tick']*.1, color='.55', ls=':', lw=.6)
        if first_detected is not None:
            ax.axvline(first_detected, color='.55', ls='--', lw=.6)
    for letter, ax in zip('ABCD', axes.ravel()):
        ax.set_title(letter, loc='left', fontsize=10, fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"Layout {learned['map_group']}: frozen-policy failure", fontsize=10)
    fig.supxlabel('Dotted line: learned choice. Dashed line: first detection in baseline.\n'
        'Target shown for offline diagnosis; checks cover finite windows.', fontsize=7)
    destination = output/(case+('_gray' if gray else ''))
    fig.savefig(destination.with_suffix('.png'), dpi=400)
    if not gray:
        fig.savefig(destination.with_suffix('.pdf'))
        with destination.with_suffix('.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(source[0]))
            writer.writeheader()
            writer.writerows(source)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with (root/'closed_loop_analysis_v1/decision_outcome_links.csv').open(encoding='utf-8') as stream:
        links = [r for r in csv.DictReader(stream) if r['method'] == 'learned_release']
    added = next(r for r in links if r['contacts_added'] == 'True')
    lost = next(r for r in links if r['success_lost'] == 'True' and r['contacts_added'] == 'False'
        and r['case_id'] != added['case_id'])
    save(output/'case_selection.json', dict(posthoc_failure_diagnosis=True,
        selection='first added-contact case and first distinct lost-success case without added contact',
        cases=[added, lost], model_retuned=False))
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'pdf.fonttype': 42, 'ps.fonttype': 42})
    for case in [added, lost]:
        draw(root, case['case_id'], case['profile'], output, gray=False)
        draw(root, case['case_id'], case['profile'], output, gray=True)
    print(dict(cases=[r['case_id'] for r in [added, lost]], color=2, grayscale=2), flush=True)


if __name__ == '__main__':
    main()
