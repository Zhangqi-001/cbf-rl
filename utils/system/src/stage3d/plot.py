"""Publication-style figures from completed original trajectories only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from .analyze import ROOT, METHODS, read, trace

NAMES = ['3C handover', '3D handover', '3D sampled CBF']
COLORS = ['#7A7A7A', '#0072B2', '#D55E00']


def save(fig, name):
    out = ROOT/'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out/f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    import csv
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
        'axes.labelsize': 9, 'legend.fontsize': 8, 'lines.linewidth': 1.5})
    rows = list(csv.DictReader((ROOT/'summary.csv').open(encoding='utf-8')))
    aggregate = read(ROOT/'aggregate.json')
    formal = [next(r for r in aggregate if r['phase'] == 'formal' and r['split'] == 'all' and r['method'] == m) for m in METHODS]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), constrained_layout=True)
    x = np.arange(3)
    axes[0].bar(x, [z['success'] for z in formal], color=COLORS, width=.62)
    for i, z in enumerate(formal):
        axes[0].text(i, z['success']+1, f"{z['success']}/88", ha='center')
    axes[0].set(ylim=(0, 90), ylabel='Task successes', title='a  Original-start closed loops')
    axes[0].set_xticks(x, NAMES, rotation=18, ha='right')
    chains = [[] for _ in METHODS]
    for i, method in enumerate(METHODS):
        for row in rows:
            if row['evaluation_phase'] == 'formal' and row['method'] == method:
                chains[i].extend(z['algorithm_chain_ms'] for z in trace(Path(row['trace'])))
        values = np.sort(chains[i])
        axes[1].plot(values, np.arange(1, len(values)+1)/len(values), label=NAMES[i], color=COLORS[i])
    axes[1].axvline(100, ls='--', color='.3', lw=1)
    axes[1].set(xlim=(0, max(160, max(np.percentile(z, 99.8) for z in chains))), ylim=(0, 1),
                xlabel='Observation + policy + safety (ms)', ylabel='Empirical CDF', title='b  Measured complete chain')
    axes[1].legend(loc='lower right', frameon=False)
    stages = ['mean_support_ms', 'mean_proposal_ms', 'mean_rollout_ms', 'mean_distance_ms']
    stage_names = ['Occupancy', 'Proposal', 'Rollout', 'Distance']
    palette = ['#CCDFE7', '#88B9C9', '#498AA3', '#12516B']
    bottom = np.zeros(3)
    for field, label, color in zip(stages, stage_names, palette):
        values = np.array([z[field] for z in formal])
        axes[2].bar(x, values, bottom=bottom, color=color, width=.62, label=label)
        bottom += values
    axes[2].set(ylabel='Mean preparation component (ms)', title='c  Retained safety computations')
    axes[2].set_ylim(0, bottom.max()*1.4)
    axes[2].set_xticks(x, NAMES, rotation=18, ha='right')
    axes[2].legend(frameon=False, fontsize=7)
    save(fig, 'outcomes_and_runtime')

    cases = ['static_4', 'fresh_500008_1', 'new3c_510006_0', 'unseen_400011_0']
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.3), constrained_layout=True)
    for ax, case in zip(axes.flat, cases):
        group = [r for r in rows if r['evaluation_phase'] == 'formal' and r['case_id'] == case]
        for i, method in enumerate(METHODS):
            row = next(r for r in group if r['method'] == method)
            original = row['original_method'] or method
            folder = Path(row['trace']).parent.parent
            event = read(folder/'events'/f'{case}_{original}.json')
            tr = trace(Path(row['trace']))
            xy = np.array([z['state'][:2] for z in tr]+[tr[-1]['state_after'][:2]])
            if i == 0:
                for poly in event['polygons']:
                    ax.add_patch(Polygon(poly, facecolor='#E2E4E6', edgecolor='#73777A', lw=.7))
                ax.plot(*event['goal'], marker='*', color='#222222', ms=8, label='Goal')
                ax.plot(*xy[0], 'o', color='#222222', ms=3)
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS[i], label=NAMES[i])
            ax.plot(*xy[-1], marker='o' if row['success'] == 'True' else 'x', color=COLORS[i], ms=5)
        ax.set(title=case, xlim=(0, 22), ylim=(0, 16), xlabel='x (m)', ylabel='y (m)', aspect='equal')
    axes[0, 0].legend(frameon=False, loc='lower right', ncol=2, fontsize=7)
    save(fig, 'paired_trajectories')

    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex='col', constrained_layout=True)
    for col, case in enumerate(['fresh_500008_1', 'static_4']):
        for i, method in enumerate(METHODS):
            row = next(r for r in rows if r['evaluation_phase'] == 'formal' and r['case_id'] == case and r['method'] == method)
            tr = trace(Path(row['trace']))
            t = np.array([z['t'] for z in tr])
            axes[0, col].plot(t, [z['state'][3] for z in tr], color=COLORS[i], label=NAMES[i])
            axes[1, col].plot(t, [len(z['active_support_edges']) for z in tr], color=COLORS[i])
            axes[2, col].plot(t, [z['terminal_margin'] for z in tr], color=COLORS[i])
            if row['first_reveal_s']:
                for ax in axes[:, col]:
                    ax.axvline(float(row['first_reveal_s']), color=COLORS[i], ls=':', lw=.8, alpha=.7)
        axes[0, col].set_title(case)
        axes[0, col].set_ylabel('Vehicle speed (m/s)')
        axes[1, col].set_ylabel('Legal support edges')
        axes[2, col].set(ylabel='Long-term terminal margin (m)', xlabel='Time (s)')
        axes[2, col].axhline(0., color='.3', lw=.7, ls='--')
    axes[0, 0].legend(frameon=False)
    save(fig, 'speed_support_terminal')

    regions = read(ROOT/'conditional_regions.json')
    counter = read(ROOT/'turn_return_counterexample.json')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, region in zip(axes[:2], regions):
        for poly in region['polygons']:
            ax.add_patch(Polygon(poly, facecolor='#E2E4E6', edgecolor='#73777A', lw=.7))
        support = np.array(region['current_target_centers'])
        p = np.array(region['center'])
        ax.scatter(support[:, 0], support[:, 1], s=8, color='#D55E00', alpha=.8, label='Initial legal support')
        for q in support[::max(1, len(support)//7)]:
            ax.plot([p[0], q[0]], [p[1], q[1]], color='#0072B2', alpha=.4, lw=.6)
        ax.add_patch(Circle(p, .05, color='#0072B2'))
        ax.annotate('Proved position ball\nr = 0.05 m', p, xytext=(2, 14.5), arrowprops=dict(arrowstyle='-', color='.3'), fontsize=8)
        ax.plot(*region['goal'], '*', color='#222222', ms=8, label='Original goal')
        ax.set(title=f"Conditional domain: seed {region['seed']}", xlim=(0,22), ylim=(0,16), aspect='equal', xlabel='x (m)', ylabel='y (m)')
    env_meta = read(Path(next(r for r in rows if r['evaluation_phase'] == 'formal' and r['case_id'] == 'f1_616_target' and r['method'] == METHODS[1])['trace']).parent.parent/'events'/'f1_616_target_dynamic_terminal_handover.json')
    for poly in env_meta['polygons']:
        axes[2].add_patch(Polygon(poly, facecolor='#E2E4E6', edgecolor='#73777A', lw=.7))
    q = np.array([z['target'] for z in counter['trajectory']])
    axes[2].plot(q[:, 0], q[:, 1], color='#D55E00', label='Legal turning future')
    axes[2].plot(*q[0], 'o', color='#D55E00', ms=4)
    axes[2].plot(*counter['parked_state'][:2], 's', color='#0072B2', ms=5, label='Parked vehicle')
    axes[2].set(title='Separation fails after legal turns', xlim=(0,22), ylim=(0,16), aspect='equal', xlabel='x (m)', ylabel='y (m)')
    axes[0].legend(frameon=False, loc='lower right', fontsize=7)
    axes[2].legend(frameon=False, loc='upper left', fontsize=7)
    save(fig, 'conditional_domain_and_counterexample')

    delay = [r for r in rows if r['evaluation_phase'] == 'latency']
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
    for i, row in enumerate(sorted(delay, key=lambda r: (r['method'], r['case_id']))):
        ax = axes.flat[i]
        tr = trace(Path(row['trace']))
        t = np.array([z['t'] for z in tr])
        ax.plot(t, [z['delay_measured_ms']+z['delay_recheck_ms'] for z in tr], color='#0072B2', lw=.8, label='Measured chain + recheck')
        ax.plot(t, [z['delay_actual_hold_ms'] for z in tr], color='#D55E00', lw=.8, alpha=.8, label='Actual input hold')
        ax.axhline(100, ls='--', color='.4', lw=.8)
        ax.set(title=f"{row['case_id']} | {'CBF' if row['method'].endswith('cbf') else 'handover'}", xlabel='Time (s)', ylabel='Time (ms)', ylim=(0, max(150, max(z['delay_measured_ms']+z['delay_recheck_ms'] for z in tr)*1.1)))
    axes[0, 0].legend(frameon=False, fontsize=7)
    save(fig, 'measured_delay_hold')
    print(json.dumps(dict(figures=len(list((ROOT/'figures').glob('*.png'))), directory=str(ROOT/'figures'))))


if __name__ == '__main__':
    main()
