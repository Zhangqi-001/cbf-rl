"""Recompute paired development outcomes and plot recorded reserve failures."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write

METHODS = ['original_feedback', 'matched_library', 'reserve_guard']
NAMES = ['Original feedback', 'Matched library', 'Reserve guard']
COLORS = ['#0072B2', '#E69F00', '#009E73']
STYLES = ['-', '--', '-.']


def trace(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def episode_details(row, records, cfg):
    timings = [r['timing'] for r in records]
    reserve = [t['backup_reserve_guard'] for t in timings if 'backup_reserve_guard' in t]
    first = lambda flags: next((float(records[i]['t']) for i, v in enumerate(flags) if v), None)
    contact_s = row.get('first_dynamic_contact_s')
    contact_speed = None
    if contact_s is not None:
        from src.stage2b.motion import move_batch
        last = records[-1]
        offset = contact_s-last['t']
        index = min(int(np.floor(offset/cfg['sub_dt'])), len(last['actuation_segments'])-1)
        segment = last['actuation_segments'][index]
        elapsed = float(np.clip(offset-index*cfg['sub_dt'], 0., cfg['sub_dt']))
        contact_speed = float(move_batch(np.array(segment['state']), np.array(segment['action']),
                                        elapsed, cfg['vmax'])[3])
    stop_s = 0.
    if row['geometric_contact']:
        for r in reversed(records):
            if r['state'][3] != 0. or r['state_after'][3] != 0.:
                break
            stop_s += .1
    keys = ['case_id', 'mechanism', 'profile', 'success', 'geometric_contact', 'timeout',
            'steps', 'selected_nonfinite_steps', 'waiting_s', 'sim_s',
            'tv_per_distance', 'accepted_reference_intervention_energy',
            'physical_rate_violations', 'truth_exclusions', 'measured_chain_p95_ms',
            'no_finite_branch_steps', 'planner_guard_rejections']
    result = {k: row.get(k) for k in keys}
    result.update(first_nonfinite_s=first([not t['selected_finite'] for t in timings]),
        detection_s=first([r['detected_ever'] for r in records]),
        first_dynamic_contact_s=contact_s,
        dynamic_contact=bool(row.get('dense_min_dynamic_gap') is not None and row['dense_min_dynamic_gap'] <= 0.),
        contact_boundary_speed=records[-1]['state_after'][3] if row['geometric_contact'] else None,
        speed_at_dense_first_dynamic_contact=contact_speed,
        strict_stationary_complete_intervals_before_contact_s=stop_s if row['geometric_contact'] else None,
        guard_missing_with_finite_options=sum(r['guard_pairs'] == 0 and r['finite_pairs'] > 0 for r in reserve),
        guard_missing_with_no_finite_options=sum(r['guard_pairs'] == 0 and r['finite_pairs'] == 0 for r in reserve),
        negative_current_value_steps=sum(r['current_value'] < -1e-6 for r in reserve),
        first_guard_unavailable_s=first([t.get('backup_reserve_guard', {}).get('guard_pairs', 1) == 0
                                       for t in timings]),
        first_current_value_negative_s=first([t.get('backup_reserve_guard', {}).get('current_value', 0.) < -1e-6
                                             for t in timings]),
        first_no_finite_successor_s=first([t.get('backup_reserve_guard', {}).get('finite_pairs', 1) == 0
                                         for t in timings]))
    return result


def figures(rows, traces, output, grayscale=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    cases = list(dict.fromkeys(r['case_id'] for r in rows))
    case_order = ['f2_511_target', 'f2_620_target', 'new4a_810005_1', 'new4a_810011_1']
    cases = [c for c in case_order if c in cases]
    palette = ['.1', '.4', '.6', '.75'] if grayscale else COLORS

    def export(fig, name):
        if grayscale:
            name += '_grayscale'
        fig.savefig(output/f'{name}.png', dpi=400)
        fig.savefig(output/f'{name}.pdf')
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7.4), constrained_layout=True)
    for index, (ax, case) in enumerate(zip(axes.flat, cases)):
        rr = [r for r in rows if r['case_id'] == case and r['profile'] == 'trace_frozen']
        event = read(Path(rr[0]['trace']).parent.parent/'events'/f'{case}_frozen_sac.json')
        for p in event['polygons']:
            ax.add_patch(Polygon(p, facecolor='.85', edgecolor='.5', lw=.6))
        for method, name, color, style in zip(METHODS, NAMES, palette, STYLES):
            row = next(r for r in rr if r['mechanism'] == method)
            records = traces[(method, row['profile'], case)]
            points = np.array([records[0]['state']] + [r['state_after'] for r in records])
            ax.plot(points[:, 0], points[:, 1], color=color, ls=style, lw=1.5, label=name)
            mark = 'x' if row['geometric_contact'] else 'o' if row['success'] else 's'
            ax.scatter(*points[-1, :2], color=color, marker=mark, s=33, zorder=4)
        longest = max(rr, key=lambda r: r['steps'])
        records = traces[(longest['mechanism'], longest['profile'], case)]
        target = np.array([r['actuation_segments'][-1]['target_evaluator'] for r in records])
        ax.plot(target[:, 0], target[:, 1], ':', color='.3', lw=.9, alpha=.8,
                label='Target (offline evaluator)')
        ax.scatter(*event['goal'], marker='*', color='black', s=65, label='Goal')
        ax.set(xlim=(0, 22), ylim=(0, 16), aspect='equal', xlabel='x (m)', ylabel='y (m)',
               title=f'{chr(97+index)}  Layout {case.split("_")[1]}')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=8)
    export(fig, 'paired_trajectories')

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for col, case in enumerate(case_order[:2]):
        for method, name, color, style in zip(METHODS, NAMES, palette, STYLES):
            records = traces[(method, 'trace_frozen', case)]
            times = [r['t'] for r in records]
            axes[0, col].plot(times, [r['state'][3] for r in records], color=color, ls=style, label=name)
            detected = next((r['t'] for r in records if r['detected_ever']), None)
            if detected is not None:
                axes[0, col].axvline(detected, color=color, ls=':', lw=.7, alpha=.5)
        axes[0, col].set(title=f'Layout {case.split("_")[1]}', ylabel='Speed (m/s)', xlabel='Time (s)')
        records = traces[('reserve_guard', 'trace_frozen', case)]
        times = np.array([r['t'] for r in records])
        detail = [r['timing']['backup_reserve_guard'] for r in records]
        for j, (key, label, color, style) in enumerate([
            ('current_value', 'Current seven-branch value', '#0072B2', '-'),
            ('best_next_value', 'Best next-boundary value', '#009E73', '--'),
            ('threshold', 'Required next value', '#E69F00', ':')]):
            if grayscale:
                color = ['.1', '.45', '.7'][j]
            axes[1, col].plot(times, [d[key] for d in detail], color=color, ls=style, lw=1.3, label=label)
        axes[1, col].axhline(0, color='.5', lw=.7)
        axes[1, col].fill_between(times, 0., 1., where=[d['guard_pairs'] == 0 for d in detail],
            transform=axes[1, col].get_xaxis_transform(), color='.88', alpha=.5, label='Guard unavailable')
        axes[1, col].set(xlabel='Time (s)', ylabel='Finite backup margin (m)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=8)
    axes[1, 1].legend(frameon=False, fontsize=7)
    export(fig, 'speed_and_backup_values')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--additional-run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    assert read(args.run/'completed.json')['complete_grid']
    output = args.output or args.run/'analysis'
    output.mkdir(exist_ok=True)
    row_paths = sorted(args.run.glob('*/*/rows/*.json'))
    if args.additional_run:
        assert read(args.additional_run/'completed.json')['complete_grid']
        row_paths += sorted(args.additional_run.glob('*/*/rows/*.json'))
    rows = [read(p) for p in row_paths]
    for mechanism in sorted({r['mechanism'] for r in rows}-set(METHODS)):
        assert mechanism == 'reserve_guard_reference_fallback'
        METHODS.append(mechanism)
        NAMES.append('Guard + reference fallback')
        COLORS.append('#CC79A7')
        STYLES.append((0, (5, 2, 1, 2)))
    traces = {(r['mechanism'], r['profile'], r['case_id']): trace(r) for r in rows}
    cfg = read(args.run/'config.json')
    details = [episode_details(r, traces[(r['mechanism'], r['profile'], r['case_id'])], cfg) for r in rows]
    csv_write(output/'episodes.csv', details)
    groups = []
    for mechanism in METHODS:
        rr = [r for r in rows if r['mechanism'] == mechanism]
        dd = [r for r in details if r['mechanism'] == mechanism]
        records = [r for key, records in traces.items() if key[0] == mechanism for r in records]
        values = [r['timing']['measured_complete_chain_wall_ms'] for r in records]
        aggregate = dict(mechanism=mechanism, episodes=len(rr), maps=len({r['map_group'] for r in rr}),
            steps=sum(r['steps'] for r in rr), policy_updates=0)
        for key in ['success', 'geometric_contact', 'timeout', 'selected_nonfinite_steps',
                    'planner_guard_rejections', 'physical_rate_violations', 'truth_exclusions', 'parity_checks']:
            aggregate[key] = sum(r[key] for r in rr)
        for key in ['guard_missing_with_finite_options', 'guard_missing_with_no_finite_options',
                    'negative_current_value_steps']:
            aggregate[key] = sum(r[key] for r in dd) if mechanism != 'original_feedback' else None
        for key in ['sim_s', 'waiting_s', 'accepted_reference_intervention_energy', 'tv_per_distance']:
            aggregate['mean_'+key] = float(np.mean([r[key] for r in rr]))
        aggregate.update(
            selected_nonfinite_fraction=aggregate['selected_nonfinite_steps']/aggregate['steps'],
            measured_sync_chain_p95_ms=float(np.percentile(values, 95)),
            measured_sync_chain_p99_ms=float(np.percentile(values, 99)),
            measured_sync_over80ms_steps=sum(v > 80. for v in values),
            dynamic_contacts=sum(r['dynamic_contact'] for r in dd),
            contacts_at_zero_speed=sum(r['speed_at_dense_first_dynamic_contact'] == 0. for r in dd
                                       if r['geometric_contact'] and r['dynamic_contact']),
            parity_max_state_error=max(r['parity_max_state_error'] for r in rr),
            parity_max_control_error=max(r['parity_max_control_error'] for r in rr))
        groups.append(aggregate)
    csv_write(output/'methods.csv', groups)
    save(output/'methods.json', groups)
    pairs = []
    for case, profile in sorted({(r['case_id'], r['profile']) for r in rows}):
        rr = [r for r in rows if (r['case_id'], r['profile']) == (case, profile)]
        pairs.append(dict(case_id=case, profile=profile, **{
            method: {k: next(r for r in rr if r['mechanism'] == method)[k]
                     for k in ['success', 'geometric_contact', 'timeout', 'steps', 'selected_nonfinite_steps']}
            for method in METHODS}))
    save(output/'paired.json', pairs)
    figures(rows, traces, output)
    figures(rows, traces, output, grayscale=True)
    save(output/'receipt.json', dict(source_sha256={p.as_posix(): sha(p) for p in row_paths},
        trace_sha256={r['trace']: sha(r['trace']) for r in rows},
        source_module_sha256=sha(Path(__file__)), independent_test=False,
        target_truth_only_for_offline_figures_and_contact_classification=True,
        persistent_certificate=False, episodes=len(rows), physical_steps=sum(r['steps'] for r in rows),
        maps=len({r['map_group'] for r in rows})))
    print(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
