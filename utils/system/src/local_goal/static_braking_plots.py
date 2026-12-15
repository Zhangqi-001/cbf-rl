"""Raw paired failure trajectories, exported separately from geometry analysis."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def trace(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        return [json.loads(s) for s in stream if s.strip()]


def plan_margin(record):
    """Do not turn an executor's undefined-check sentinel into a distance."""
    timing = record['timing']
    undefined = timing['executor_deadline_miss'] or timing['continuation_scope'] in {
        'unverified_previous_input', 'executor_deadline_miss_uncertified'}
    return np.nan if undefined else timing['selected_margins']['static']


def draw(old, new, cfg, path, gray=False):
    a, b = trace(old), trace(new)
    colors = ['#333333', '#888888'] if gray else ['#0072B2', '#D55E00']
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2), layout='constrained')
    xy, speed, acceleration, margin = axes.ravel()
    geometry = read(Path(new['source_row']).parent.parent/'events'/f'{new["case_id"]}_frozen_sac.json')
    for poly in geometry['polygons']:
        xy.add_patch(Polygon(poly, closed=True, facecolor='.9', edgecolor='.65', linewidth=.5))
    exported = []
    for row, records, color, style, label in [(old, a, colors[0], '--', 'Baseline'),
        (new, b, colors[1], '-', 'Static brake')]:
        t = np.array([q['t'] for q in records])
        state = np.array([q['state'] for q in records]+[records[-1]['state_after']])
        xy.plot(state[:, 0], state[:, 1], style, color=color, lw=1.5, label=label)
        xy.plot(*state[-1, :2], marker='X' if row['geometric_contact'] else 's',
            color=color, ms=5, linestyle='none')
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array([
            cfg['vehicle_length']/2, cfg['vehicle_width']/2])
        angle = state[-1, 2]
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy.add_patch(Polygon(corners@rotation.T+state[-1, :2], closed=True,
            facecolor='none', edgecolor=color, linewidth=.8, linestyle=style))
        speed.plot(np.r_[t, t[-1]+cfg['dt']], state[:, 3], style, color=color, lw=1.25)
        u = np.array([q['physical_input'] for q in records])
        acceleration.step(t, u[:, 0], where='post', linestyle=style, color=color, lw=1.)
        m = np.array([plan_margin(q) for q in records])
        margin.plot(t, m, style, color=color, lw=1.)
        for q, value in zip(records, m):
            exported.append(dict(method=label, t_s=q['t'], x_m=q['state'][0], y_m=q['state'][1],
                speed_m_s=q['state'][3], acceleration_m_s2=q['physical_input'][0],
                next_plan_static_margin_m=float(value) if np.isfinite(value) else None,
                next_plan_static_margin_defined=bool(np.isfinite(value)),
                raw_selected_static=q['timing']['selected_margins']['static'],
                continuation_scope=q['timing']['continuation_scope'],
                executor_deadline_miss=q['timing']['executor_deadline_miss']))
    targets = np.array([q['actuation_segments'][0]['target_before_evaluator'] for q in b]+
        [b[-1]['actuation_segments'][-1]['target_evaluator']])
    if new['target_present']:
        xy.plot(targets[:, 0], targets[:, 1], ':', color='.45', lw=.8, label='Target, guard run')
        xy.plot(*targets[-1], '.', color='.35', ms=5)
        xy.add_patch(Circle(targets[-1], cfg['target_radius'], facecolor='none', edgecolor='.4', lw=.7))
    first = new['guard_first_change_s']
    if first is not None:
        for ax in [speed, acceleration, margin]:
            ax.axvline(first, color='.5', ls=':', lw=.7)
        idx = min(round(first/cfg['dt']), len(b)-1)
        xy.plot(*b[idx]['state'][:2], 'o', markerfacecolor='white', markeredgecolor=colors[1], ms=5)
    points = np.array([q['state'][:2] for q in a+b])
    lo, hi = points.min(0)-1.6, points.max(0)+1.6
    xy.set(xlim=(max(0, lo[0]), min(cfg['world'][0], hi[0])),
        ylim=(max(0, lo[1]), min(cfg['world'][1], hi[1])), xlabel='x (m)', ylabel='y (m)')
    xy.set_aspect('equal', adjustable='box')
    xy.legend(frameon=False, loc='best', fontsize=7)
    speed.set(xlabel='Time (s)', ylabel='Speed (m/s)', ylim=(-.05, cfg['vmax']+.05))
    acceleration.set(xlabel='Time (s)', ylabel='Actual acceleration (m/s²)')
    margin.set(xlabel='Time (s)', ylabel='Next-plan static margin (m)')
    margin.axhline(0, color='.5', lw=.7)
    for i, ax in enumerate(axes.ravel()):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title('ABCD'[i], loc='left', fontweight='bold', fontsize=10)
    title = f"Layout {new['map_group']}, {new['profile'].replace('_', ' ')}"
    fig.suptitle(title, fontsize=10)
    fig.supxlabel('One development trajectory per method. Dotted line: guard decision (next interval).\n'
        'Panel D gaps: next-plan check undefined after executor deadline miss or unverified hold.', fontsize=7)
    if gray:
        fig.savefig(path.with_name(path.name+'_gray').with_suffix('.png'), dpi=400)
    else:
        fig.savefig(path.with_suffix('.pdf'), metadata={'Creator': 'Matplotlib'})
        fig.savefig(path.with_suffix('.png'), dpi=400)
        with path.with_suffix('.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(exported[0]))
            writer.writeheader()
            writer.writerows(exported)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.root)
    cfg = read(args.config)
    base = read(cfg['base_config'])
    out = Path(args.output)
    out.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .7})
    figures = []
    for failure in cfg['targeted_failures']:
        case_id, profile = failure['case_id'], failure['profile']
        old = read(Path(cfg['baseline_references'])/'fresh/base_sac'/profile/'rows'/f'{case_id}_frozen_sac.json')
        new = read(root/'evaluation_v1/fresh/static_guard'/profile/'rows'/f'{case_id}_frozen_sac.json')
        new['source_row'] = (root/'evaluation_v1/fresh/static_guard'/profile/'rows'/f'{case_id}_frozen_sac.json').as_posix()
        name = f'{case_id}_{profile}'
        draw(old, new, base, out/name)
        draw(old, new, base, out/name, gray=True)
        figures.append(name)
    (out/'completed.json').write_text(json.dumps(dict(state='completed', figures=figures,
        vector_pdf=True, png_dpi=400, grayscale=True, deterministic_case_traces=True,
        no_torch_import=True, undefined_check_sentinels_masked=True,
        missing_static_margin='undefined next-plan check; no geometric distance asserted',
        guard_vertical_line='selection time; selected control applies next interval'), indent=2), encoding='utf-8')
    print(dict(figures=figures, output=str(out)), flush=True)


if __name__ == '__main__':
    main()
