"""Publication-style diagnostic figures generated only from saved experiment data."""
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path('results/stage3c_20261105')
OUT = ROOT/'figures'
METHODS = ['sac_old_filter', 'sac_handover_filter', 'sac_backup_cbf']
LABELS = ['Original filter', 'Handover filter', 'Sampled backup CBF']
COLORS = ['#0072B2', '#E69F00', '#009E73']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def save(fig, name):
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT/f'{name}.{suffix}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def geometry(ax, meta):
    for polygon in meta['polygons']:
        ax.add_patch(Polygon(polygon, facecolor='#e3e5e7', edgecolor='#73777b', lw=.7))
    ax.scatter(*meta['goal'], marker='*', s=60, color='#333333', label='Goal', zorder=6)
    ax.set(xlim=(0, 22), ylim=(0, 16), xlabel='x (m)', ylabel='y (m)', aspect='equal')


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
        'axes.spines.right': False, 'pdf.fonttype': 42})
    aggregate = read(ROOT/'aggregate.json')
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), layout='constrained')
    splits = ['regression_development', 'regression_stage3a', 'prior_fresh', 'stage3c_fresh']
    titles = ['Development regression', 'Stage 3A regression', 'Stage 3B fresh reuse', 'Stage 3C fresh']
    for ax, split, title in zip(axes, splits, titles):
        rows = [next(r for r in aggregate if (r['split'], r['method']) == (split, m)) for m in METHODS]
        bars = ax.bar(range(3), [r['success']/r['n']*100 for r in rows], color=COLORS, width=.65)
        for bar, row in zip(bars, rows):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f'{row["success"]}/{row["n"]}', ha='center', fontsize=8)
            if row['geometric_contact']:
                ax.text(bar.get_x()+bar.get_width()/2, 4, f'{row["geometric_contact"]} contact', ha='center', fontsize=7, color='white')
        ax.set(ylim=(0, 112), xticks=range(3), xticklabels=['Old', 'Hand.', 'CBF'], title=title)
    axes[0].set_ylabel('Success (%)')
    save(fig, 'success_and_contact')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout='constrained')
    for ax, field, ylabel in zip(axes, ['mean_online_ms', 'p95_online_ms', 'over100_fraction'],
                                  ['Complete-loop mean (ms)', 'Complete-loop P95 (ms)', 'Steps above 100 ms (%)']):
        for m, color, label in zip(METHODS, COLORS, LABELS):
            data = [next(r for r in aggregate if (r['split'], r['method']) == (s, m)) for s in splits]
            ax.plot(range(4), [r[field]*(100 if field == 'over100_fraction' else 1) for r in data], color=color, marker='o', label=label)
        ax.set(xticks=range(4), xticklabels=['Dev.', '3A reg.', '3B fresh', '3C fresh'], ylabel=ylabel)
    axes[1].axhline(100, ls='--', color='#777777', lw=.8)
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, 'computation_cost')
    rows = [read(p) for p in (ROOT/'regression').glob('*/rows/*.json')]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout='constrained')
    for index, case in enumerate(['fresh_500008_1', 'unseen_400007_1']):
        group = [next(r for r in rows if r['case_id'] == case and r['method'] == m) for m in METHODS]
        folder = Path(group[0]['trace']).parent.parent if 'trace' in group[0] else ROOT/'regression'/f'{group[0]["split"]}_{METHODS[0]}'
        meta = read(folder/'events'/f'{case}_{METHODS[0]}.json')
        geometry(axes[index, 0], meta)
        axes[index, 0].set_title(case, loc='left', fontsize=9)
        for row, method, label, color in zip(group, METHODS, LABELS, COLORS):
            tr = trace(ROOT/'regression'/f'{row["split"]}_{method}'/'traces'/f'{case}_{method}.jsonl.gz')
            states = np.array([z['state'] for z in tr]+[tr[-1]['state_after']])
            t = np.array([z['t'] for z in tr])
            axes[index, 0].plot(states[:, 0], states[:, 1], color=color, label=label, lw=1.4)
            axes[index, 0].scatter(*states[-1, :2], marker='x' if row['collision'] else 'o', s=25, color=color, zorder=5)
            axes[index, 1].plot(t, states[:-1, 3], color=color, label=label, lw=1.1)
            if method == 'sac_backup_cbf':
                axes[index, 2].plot(t, [z.get('static_backup_margin', np.nan) for z in tr], label='Static backup', color=color)
                axes[index, 2].plot(t, [z['backup_margin'] for z in tr], label='Joint finite horizon', color='#0072B2', lw=1)
                axes[index, 2].plot(t, [z['terminal_margin'] for z in tr], label='Joint terminal', color='#CC79A7', ls=':', lw=1)
        axes[index, 1].set(xlabel='Simulation time (s)', ylabel='Speed (m/s)')
        axes[index, 2].axhline(0, color='#777777', lw=.7)
        axes[index, 2].set(xlabel='Simulation time (s)', ylabel='Margin (m)', ylim=(-3, 2))
    axes[0, 0].legend(fontsize=7, frameon=False, loc='lower left')
    axes[0, 2].legend(fontsize=7, frameon=False, loc='lower right')
    save(fig, 'known_failure_recovery')
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), layout='constrained')
    for index, case in enumerate(['fresh_500008_1', 'unseen_400007_1']):
        row = next(r for r in rows if r['case_id'] == case and r['method'] == 'sac_backup_cbf')
        tr = trace(ROOT/'regression'/f'{row["split"]}_sac_backup_cbf'/'traces'/f'{case}_sac_backup_cbf.jsonl.gz')
        t = np.array([z['t'] for z in tr])
        nominal = np.array([z['nominal'] for z in tr])
        executed = np.array([z['action'] for z in tr])
        detection = next((z['t'] for z in tr if z['update'].get('first_detection')), None)
        loss = next((z['t'] for z in tr if not z['valid_plans']), None)
        for j, ylabel in enumerate(['Acceleration (m/s²)', 'Curvature (1/m)']):
            ax = axes[index, j]
            ax.plot(t, nominal[:, j], color='#777777', ls=':', lw=1, label='SAC nominal')
            ax.plot(t, executed[:, j], color=COLORS[2], lw=1.1, label='Executed')
            if detection is not None:
                ax.axvline(detection, color='#CC79A7', ls='--', lw=.8, label='First detection')
            if loss is not None:
                ax.axvline(loss, color='#E69F00', ls='-.', lw=.8, label='First full-pool loss')
            ax.set(xlabel='Simulation time (s)', ylabel=ylabel)
            ax.set_title(case, fontsize=9, loc='left')
    axes[0, 0].legend(fontsize=7, frameon=False)
    save(fig, 'control_execution')
    failures = read(ROOT/'failure_diagnosis.json')
    event = next(r for r in failures if r['method'] == 'base_sac_reference')
    with gzip.open(event['windows'], 'rt') as stream:
        windows = json.load(stream)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), layout='constrained')
    for column, win in enumerate(windows):
        ax = axes[0, column]
        geometry(ax, win)
        trajectory = np.array(win['previous_suffix'])
        ax.plot(trajectory[:, 0], trajectory[:, 1], color=COLORS[0], label='Shifted backup', lw=1.7)
        ax.scatter(*win['state'][:2], marker='o', s=22, color='#333333', zorder=6)
        q = next(r for r in win['occupancy'] if r['relative_tick'] == 46)
        points = np.array(q['positions'])
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], s=2, color='#E69F00', alpha=.15, label='New-tail occupancy')
        ax.set_title(f'Observation {win["tick"]*.1:.1f} s; tail {q["absolute_tick"]*.1:.1f} s', fontsize=9)
        ax = axes[1, column]
        margins = np.array(win['suffix_adjusted'])
        ax.plot(np.arange(len(margins))*.1, margins[:, 0], color=COLORS[2], label='Static')
        ax.plot(np.arange(len(margins))*.1, margins[:, 1], color=COLORS[0], label='Dynamic')
        ax.axhline(0, color='#777777', lw=.7)
        ax.axvline(4.5, color='#E69F00', ls='--', lw=.8)
        ax.set(xlabel='Relative prediction time (s)', ylabel='Adjusted margin (m)', ylim=(-.5, 3.5))
    axes[0, 0].legend(fontsize=7, frameon=False, loc='lower left')
    axes[1, 0].legend(fontsize=7, frameon=False)
    save(fig, 'rolling_window_occupancy')
    print(str(OUT))


if __name__ == '__main__':
    main()
