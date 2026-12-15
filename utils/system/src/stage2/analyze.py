"""Paired, common-prefix mechanism metrics; plots use actual saved trajectories."""
import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from .experiment import save_json
from .safety import SCALE


def read_trace(run, row):
    path = run / 'traces' / f'{row["case_id"]}_{row["method"]}.jsonl.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def aggregate(rows):
    groups = {}
    for method in sorted({r['method'] for r in rows}):
        selected = [r for r in rows if r['method'] == method]
        successful = [r for r in selected if r['success']]
        groups[method] = dict(n=len(selected), successes=sum(r['success'] for r in selected),
                              collisions=sum(r['collision'] for r in selected), timeouts=sum(r['timeout'] for r in selected),
                              mean_success_time_s=float(np.mean([r['travel_time_s'] for r in successful])) if successful else None)
        for field in ['waiting_s', 'stall_steps', 'tv_acceleration', 'tv_curvature', 'tv_normalized',
                      'mean_intervention', 'mean_online_ms', 'p95_online_ms', 'initialization_s',
                      'recovery_failure_steps', 'qp_infeasible_steps', 'qp_numerical_failure_steps', 'backup_steps']:
            groups[method]['mean_' + field] = float(np.mean([r[field] for r in selected]))
        for field in ['truth_exclusions', 'rate_violation_steps', 'recovery_failure_steps',
                      'qp_infeasible_steps', 'qp_numerical_failure_steps', 'backup_steps']:
            groups[method]['total_' + field] = int(sum(r[field] for r in selected))
        groups[method]['recovery_failure_episodes'] = sum(r['recovery_failure_steps'] > 0 for r in selected)
        groups[method]['online_step_weighted_mean_ms'] = float(sum(r['mean_online_ms'] * r['steps'] for r in selected) / sum(r['steps'] for r in selected))
        for category in sorted({r['category'] for r in selected}):
            subset = [r for r in selected if r['category'] == category]
            groups[method][category] = dict(n=len(subset), successes=sum(r['success'] for r in subset),
                                           collisions=sum(r['collision'] for r in subset), timeouts=sum(r['timeout'] for r in subset))
    return groups


def paired(base_run, candidate_run, base_rows, candidate_rows, method):
    output = []
    candidates = {r['case_id']: r for r in candidate_rows if r['method'] == method}
    for b in base_rows:
        if b['method'] != 'route_naive':
            continue
        c = candidates[b['case_id']]
        tb, tc = read_trace(base_run, b), read_trace(candidate_run, c)
        n = min(len(tb), len(tc))
        ab = np.array([r['action'] for r in tb[:n]])
        ac = np.array([r['action'] for r in tc[:n]])
        tvb = float(np.linalg.norm(np.diff(np.r_[np.zeros((1, 2)), ab], axis=0) / SCALE, axis=1).sum())
        tvc = float(np.linalg.norm(np.diff(np.r_[np.zeros((1, 2)), ac], axis=0) / SCALE, axis=1).sum())
        common_success = b['success'] and c['success']
        output.append(dict(case_id=b['case_id'], category=b['category'], common_prefix_steps=n,
                           base_success=b['success'], candidate_success=c['success'],
                           base_collision=b['collision'], candidate_collision=c['collision'],
                           base_tv_prefix=tvb, candidate_tv_prefix=tvc, tv_delta=tvc-tvb,
                           common_success=common_success,
                           travel_delta_s=c['travel_time_s']-b['travel_time_s'] if common_success else None,
                           waiting_delta_s=c['waiting_s']-b['waiting_s'],
                           base_reveal=b['first_reveal_s'], candidate_reveal=c['first_reveal_s']))
    same_success = [r for r in output if r['common_success']]
    summary = dict(pairs=len(output), mean_prefix_tv_base=float(np.mean([r['base_tv_prefix'] for r in output])),
                   mean_prefix_tv_candidate=float(np.mean([r['candidate_tv_prefix'] for r in output])),
                   mean_prefix_tv_delta=float(np.mean([r['tv_delta'] for r in output])),
                   tv_improved_pairs=sum(r['tv_delta'] < -1e-5 for r in output),
                   newly_successful=sum(not r['base_success'] and r['candidate_success'] for r in output),
                   lost_successes=sum(r['base_success'] and not r['candidate_success'] for r in output),
                   common_success_pairs=len(same_success),
                   mean_common_success_time_delta_s=float(np.mean([r['travel_delta_s'] for r in same_success])) if same_success else None,
                   mean_common_success_prefix_tv_delta=float(np.mean([r['tv_delta'] for r in same_success])) if same_success else None)
    return output, summary


def plots(root, rows, sources, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 300})
    dest = root / 'figures'
    dest.mkdir(exist_ok=True)
    methods = ['route_visible', 'route_naive', 'route_candidate_v0', 'dwa_candidate_v0']
    if 'route_candidate_v1' in metrics:
        methods = ['route_visible', 'route_naive', 'route_candidate_v0', 'route_candidate_v1', 'dwa_candidate_v1']
    methods = [m for m in methods if m in metrics]
    names = {'route_visible':'Visible', 'route_naive':'Naive', 'route_candidate_v0':'Proximal v0',
             'route_candidate_v1':'Event v1', 'dwa_candidate_v0':'DWA + v0', 'dwa_candidate_v1':'DWA + v1'}
    colors = ['#56B4E9', '#000000', '#E69F00', '#009E73', '#0072B2']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), layout='constrained')
    x = np.arange(len(methods))
    success = np.array([metrics[m]['successes'] for m in methods])
    collision = np.array([metrics[m]['collisions'] for m in methods])
    timeout = np.array([metrics[m]['timeouts'] for m in methods])
    axes[0].bar(x, success, color='#009E73', label='Success')
    axes[0].bar(x, collision, bottom=success, color='#D55E00', label='Collision', hatch='//')
    axes[0].bar(x, timeout, bottom=success+collision, color='#CCCCCC', label='Timeout', hatch='..')
    axes[0].set_ylabel('Configurations (n = 24)')
    axes[0].legend(frameon=False, fontsize=7, loc='lower left', bbox_to_anchor=(0., 1.02), ncol=3, borderaxespad=0.)
    axes[1].bar(x, [metrics[m]['mean_tv_normalized'] for m in methods], color=colors[:len(methods)])
    axes[1].set_ylabel('Mean normalized control TV')
    axes[2].bar(x, [metrics[m]['online_step_weighted_mean_ms'] for m in methods], color=colors[:len(methods)])
    axes[2].set_ylabel('Full online mean (ms / step)')
    for i, ax in enumerate(axes):
        ax.set_xticks(x, [names[m] for m in methods], rotation=25, ha='right')
        ax.text(-.12, 1.04, 'ABC'[i], transform=ax.transAxes, fontweight='bold')
    for suffix in ['png', 'pdf']:
        fig.savefig(dest / f'mechanism_summary.{suffix}', bbox_inches='tight')
    plt.close(fig)
    # All trajectory examples are predeclared: the preserved old counterexample.
    case = 'f2_511_target'
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained')
    plotted = ['route_naive', 'route_candidate_v0'] + (['route_candidate_v1'] if 'route_candidate_v1' in metrics else [])
    for i, method in enumerate(plotted):
        row = next(r for r in rows if r['method'] == method and r['case_id'] == case)
        run = sources[method]
        trace = read_trace(run, row)
        kp = run / 'keyframes' / f'{case}_{method}.json.gz'
        with gzip.open(kp, 'rt', encoding='utf-8') as f:
            key = json.load(f)
        states = np.array([z['state'] for z in trace])
        targets = np.array([z['target_evaluator'] for z in trace])
        times = np.array([z['t'] for z in trace])
        for poly in key['polygons']:
            axes[0].fill(*np.array(poly).T, color='.75', zorder=0)
        axes[0].plot(states[:, 0], states[:, 1], label=names[method], color=colors[i+1])
        if i == 0:
            axes[0].plot(targets[:, 0], targets[:, 1], '--', lw=1., color='#CC79A7', label='Target (evaluation)')
        axes[1].plot(times, [z['action'][0] for z in trace], color=colors[i+1], label=names[method])
        axes[2].plot(times, [z['backup_margin'] for z in trace], color=colors[i+1], label=names[method])
        if row['first_reveal_s'] is not None:
            axes[1].axvline(row['first_reveal_s'], color=colors[i+1], ls=':', lw=.8)
    axes[0].set(xlim=(0, 22), ylim=(0, 16), xlabel='x (m)', ylabel='y (m)')
    axes[0].set_aspect('equal')
    axes[0].legend(frameon=False, fontsize=7, loc='lower left')
    axes[1].set(xlabel='Time (s)', ylabel='Executed acceleration (m/s²)')
    axes[2].set(xlabel='Time (s)', ylabel='Finite recovery margin (m)')
    axes[2].axhline(0., color='.5', ls='--', lw=.8)
    for i, ax in enumerate(axes):
        ax.text(-.12, 1.04, 'ABC'[i], transform=ax.transAxes, fontweight='bold')
    for suffix in ['png', 'pdf']:
        fig.savefig(dest / f'counterexample_1023.{suffix}', bbox_inches='tight')
    plt.close(fig)
    method = 'route_candidate_v1' if 'route_candidate_v1' in metrics else 'route_candidate_v0'
    with gzip.open(sources[method] / 'keyframes' / f'{case}_{method}.json.gz', 'rt', encoding='utf-8') as f:
        frames = json.load(f)['frames']
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1), layout='constrained')
    times = [f['t'] for f in frames]
    axes[0].plot(times, [f['update']['old_count'] for f in frames], 'o--', ms=3, color='#E69F00', label='Before observation')
    axes[0].plot(times, [f['update']['new_count'] for f in frames], 's-', ms=3, color='#0072B2', label='After observation')
    axes[0].set_ylabel('Active motion hypotheses')
    axes[0].set_yscale('log')
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].plot(times, [f['h_before'][1] for f in frames], 'o--', ms=3, color='#E69F00')
    axes[1].plot(times, [f['h_after'][1] for f in frames], 's-', ms=3, color='#0072B2')
    axes[1].set_ylabel('Current dynamic margin (m)')
    axes[2].plot(times, [np.linalg.norm(np.array(f['A_after']) - np.array(f['A_before'])) for f in frames], 'o-', ms=3, color='#009E73')
    axes[2].set_ylabel('Constraint Jacobian change (norm)')
    for i, ax in enumerate(axes):
        ax.set_xlabel('Observation event time (s)')
        ax.text(-.12, 1.04, 'ABC'[i], transform=ax.transAxes, fontweight='bold')
    for suffix in ['png', 'pdf']:
        fig.savefig(dest / f'observation_updates_1023.{suffix}', bbox_inches='tight')
    plt.close(fig)


def main():
    root = Path(sys.argv[1])
    base_run = root / 'main_v0'
    runs = [base_run] + ([root / 'targeted_v1'] if (root / 'targeted_v1' / 'finished.json').exists() else [])
    rows, sources = [], {}
    for run in runs:
        for p in sorted((run / 'rows').glob('*.json')):
            row = json.loads(p.read_text())
            rows.append(row)
            sources[row['method']] = run
    metrics = aggregate(rows)
    save_json(root / 'aggregate.json', metrics)
    for version in ['v0', 'v1']:
        method = 'route_candidate_' + version
        if method not in metrics:
            continue
        pair_rows, pair_summary = paired(base_run, sources[method], rows, rows, method)
        save_json(root / f'paired_{version}.json', dict(summary=pair_summary, pairs=pair_rows))
    final_methods = ['route_visible', 'route_naive', 'route_candidate_v1', 'dwa_candidate_v1'] if len(runs) > 1 else ['route_visible', 'route_naive', 'route_candidate_v0', 'dwa_candidate_v0']
    selected = [r for r in rows if r['method'] in final_methods]
    with (root / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(selected)
    if '--no-plots' not in sys.argv:
        plots(root, rows, sources, metrics)
    print(json.dumps(dict(aggregate=metrics, final_methods=final_methods)), flush=True)


if __name__ == '__main__':
    main()
