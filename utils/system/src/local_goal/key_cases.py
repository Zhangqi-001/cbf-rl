"""Compare saved key-case trajectories without changing any evaluation outcome."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import CONFIG, csv_write, read, save, sha


KEYS = ['f2_511_target', 'f2_620_target', 'new4a_810005_1', 'new4a_810011_1']


def load_trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def first_difference(records, reference, field):
    old = {round(z['t'], 8): z for z in reference}
    for row in records:
        prior = old.get(round(row['t'], 8))
        if prior is None:
            continue
        left = row['timing'].get(field) if field == 'proposal_request' else row[field]
        right = prior['timing'].get(field) if field == 'proposal_request' else prior[field]
        # A missing request is a scheduling difference, not a numeric action.
        if left is not None and right is not None and np.max(np.abs(np.asarray(left)-right)) > 1e-6:
            return row['t']
    return None


def contact_state(records, contact_s, dt):
    if contact_s is None:
        return None
    for row in records:
        if row['t']-1e-8 <= contact_s <= row['t']+dt+1e-8:
            segments = row['actuation_segments']
            j = min(len(segments)-1, max(0, int((contact_s-row['t'])/dt*len(segments))))
            segment = segments[j]
            start = row['t'] + j*dt/len(segments)
            fraction = np.clip((contact_s-start)/(dt/len(segments)), 0, 1)
            return (np.asarray(segment['state']) + fraction*(np.asarray(segment['state_after'])-segment['state'])).tolist()
    raise AssertionError('Contact timestamp outside the saved physical intervals')


def metrics(row, records, reference, dt):
    detect = next((z['t']+dt for z in records if z['detected_ever']), None)
    rest = next((z['t']+dt for z in records if z['t'] > 1 and z['state_after'][3] < .1), None)
    contact = row.get('first_dynamic_contact_s')
    at_contact = contact_state(records, contact, dt)
    stopped_since = None
    if contact is not None:
        for z in records:
            if z['t'] >= contact:
                break
            if z['state_after'][3] > 1e-6:
                stopped_since = None
            elif stopped_since is None:
                stopped_since = z['t']+dt
    return dict(case_id=row['case_id'], profile=row['profile'], method=row['method'],
        success=row['success'], geometric_contact=row['geometric_contact'], timeout=row['timeout'],
        collision_class=row['collision_class'], sim_s=row['sim_s'], first_detection_s=detect,
        first_rest_s=rest, legacy_first_rest_interval_start_s=row.get('first_rest_s'),
        first_request_difference_s=first_difference(records, reference, 'proposal_request'),
        first_physical_difference_s=first_difference(records, reference, 'physical_input'),
        first_dynamic_contact_s=contact, interpolated_contact_state=at_contact,
        low_speed_at_contact=bool(at_contact is not None and at_contact[3] < .1),
        stopped_at_contact=bool(at_contact is not None and at_contact[3] <= 1e-6),
        stopped_duration_before_contact_s=(max(0., contact-stopped_since)
            if contact is not None and stopped_since is not None else None),
        no_valid_backup_steps=row['no_valid_backup_steps'], waiting_s=row['waiting_s'],
        accepted_requests=row['planner_accepted'], stale_rejected=row['stale_rejected'],
        continuation_failures=row['continuation_failures'],
        finite_selected_steps=sum(bool(z['timing'].get('selected_finite')) for z in records),
        immediate_selected_steps=sum(bool(z['timing'].get('selected_immediate')) for z in records),
        persistent_certified_steps=row['persistent_certified_steps'], trace=row['trace'])


def figures(rows, traces, events, methods, cfg, output, profile):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from src.unstructured_v1.geometry import circle_rectangle_gap
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 9,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#0072B2', '#009E73', '#D55E00', '#CC79A7']
    styles = ['-', '--', '-.', ':']
    names = {'frozen_sac': 'Frozen SAC', 'plain_residual_500k': 'Plain SAC, 500k',
        'masked_outcome_residual_500k': 'Outcome-guided SAC, 500k',
        'masked_v3b_selector': 'Frozen outcome selector',
        'masked_v4_supported_selector': 'Supported outcome selector',
        'masked_v4_adapted_selector': 'Adapted outcome selector'}
    for case in KEYS:
        for gray in [False, True]:
            fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), layout='constrained')
            position, speed, gap_axis, margin = axes.flat
            event = events[(case, profile)]
            for polygon in event['polygons']:
                position.add_patch(Polygon(polygon, facecolor='.91', edgecolor='.65', lw=.5))
            for i, method in enumerate(methods):
                records = traces[(case, profile, method)]
                row = rows[(case, profile, method)]
                state = np.asarray([z['state_after'] for z in records])
                tt = np.asarray([z['t']+cfg['dt'] for z in records])
                target = np.asarray([z['actuation_segments'][-1]['target_evaluator'] for z in records])
                color = str(.10+i*.21) if gray else colors[i % len(colors)]
                style = styles[i % len(styles)]
                label = names.get(method, method)
                position.plot(state[:, 0], state[:, 1], style, color=color, lw=1.25, label=label)
                position.scatter(*state[-1, :2], color=color, s=20,
                    marker='x' if row['geometric_contact'] else 's' if row['success'] else 'o', zorder=4)
                speed.plot(tt, state[:, 3], style, color=color, lw=1.1)
                gaps = [circle_rectangle_gap(x, y, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
                    for x, y in zip(state, target)]
                gap_axis.plot(tt, gaps, style, color=color, lw=1.1)
                full = np.asarray([z['timing']['selected_margins']['full'] for z in records])
                valid = full > -90
                # Preserve gaps in failed/undefined checks; never join across them.
                margin.plot(tt, np.where(valid, full, np.nan), style, color=color, lw=1.1)
                contact = row.get('first_dynamic_contact_s')
                if contact is not None:
                    gap_axis.scatter(contact, 0, color=color, marker='x', s=22, zorder=5)
                detection = next((z['t']+cfg['dt'] for z in records if z['detected_ever']), None)
                if detection is not None:
                    speed.axvline(detection, color=color, lw=.6, alpha=.35)
            # This is offline evaluator geometry, never an online feature.
            position.plot(target[:, 0], target[:, 1], ':', color='.35', lw=.9, label='Target (offline truth)')
            position.set(xlabel='World x (m)', ylabel='World y (m)', title=f'a  Layout {case.split("_")[1]}',
                xlim=(0, cfg['world'][0]), ylim=(0, cfg['world'][1]))
            position.set_aspect('equal', adjustable='box')
            position.legend(fontsize=6, frameon=True, facecolor='white', edgecolor='none', loc='best')
            speed.set(xlabel='Time (s)', ylabel='Ego speed (m/s)', title='b  Speed and first detection')
            gap_axis.set(xlabel='Time (s)', ylabel='Ego–target gap (m)', title='c  Physical-boundary geometric gap')
            margin.set(xlabel='Time (s)', ylabel='Window margin (m)', title='d  Selected finite-window check')
            gap_axis.axhline(0, color='.3', lw=.7)
            margin.axhline(0, color='.3', lw=.7)
            for axis in [speed, gap_axis, margin]:
                axis.set_xlim(left=0)
            suffix = '_grayscale' if gray else ''
            for extension in ['png'] if gray else ['png', 'pdf', 'svg']:
                fig.savefig(output/f'{case}_{profile}{suffix}.{extension}', dpi=600, facecolor='white')
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, type=Path)
    parser.add_argument('--methods', nargs='+', required=True)
    parser.add_argument('--reference', default='frozen_sac')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--figures', action='store_true')
    parser.add_argument('--figure-profile', default='trace_frozen')
    args = parser.parse_args()
    cfg = read(CONFIG)
    rows, traces, events, sources = {}, {}, {}, {}
    for run in args.runs:
        assert read(run/'completed.json')['complete_grid'], run
        for path in sorted(run.glob('*/rows/*.json')):
            row = read(path)
            if row['case_id'] not in KEYS or row['method'] not in args.methods:
                continue
            key = (row['case_id'], row['profile'], row['method'])
            assert key not in rows, key
            assert row['policy_updates'] == 0
            rows[key] = row
            traces[key] = load_trace(row['trace'])
            sources[path.as_posix()] = sha(path)
            sources[row['trace']] = sha(row['trace'])
            if row['method'] == args.reference:
                # Inherited immutable rows retain the original trace location.
                event_path = Path(row['trace']).parent.parent/'events'/f'{row["case_id"]}_{row["method"]}.json'
                events[(row['case_id'], row['profile'])] = read(event_path)
                sources[event_path.as_posix()] = sha(event_path)
    profiles = sorted({k[1] for k in rows})
    expected = {(c, p, m) for c in KEYS for p in profiles for m in args.methods}
    assert expected and set(rows) == expected, expected-set(rows)
    result = [metrics(rows[key], traces[key], traces[(*key[:2], args.reference)], cfg['dt'])
        for key in sorted(rows)]
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output/'metrics.csv', result)
    save(args.output/'metrics.json', result)
    save(args.output/'receipt.json', dict(source_files=sources, methods=args.methods, profiles=profiles,
        paired_cases=len(KEYS), evaluation_rows=len(result), policy_updates=0,
        scope='saved development trajectories; hidden truth used only in offline geometric interpretation',
        contact_state='linear interpolation within the audited physical integration substep',
        physical_input_boundary='t', detection_and_rest_boundary='t+dt',
        rest_definition='first state_after speed < 0.1m/s after t>1s; legacy row stored interval start',
        contact_stop_definition='interpolated contact speed <= 1e-6m/s', no_trajectory_smoothing=True))
    lines = ['# 四个关键配置的实际执行复核', '',
        '所有行来自完整开发评价。请求差异与实际输入差异分别计算；显露/停车使用本步结束边界，控制输入使用本步起点。'
        '图中几何真值只作离线解释，接触分类沿用原稠密几何审计。低速阈值为0.1m/s，接触时静止以速度不超过1e-6m/s判定。'
        '旧汇总first_rest_s记录区间起点，本复核另存该原值，并将state_after对应的结束边界单列，历史汇总不改写。', '',
        '| 配置 | 延迟 | 方法 | 结果 | 用时s | 首次请求差异s | 首次输入差异s | 接触时停车 | 无备用步 |',
        '|---|---|---|---|---:|---:|---:|---|---:|']
    fmt = lambda v: 'NA' if v is None else f'{v:.2f}'
    for row in result:
        outcome = '成功' if row['success'] else '实体接触' if row['geometric_contact'] else '超时' if row['timeout'] else row['collision_class']
        stopped = '是' if row['stopped_at_contact'] else '否' if row['geometric_contact'] else 'NA'
        lines.append(f'| {row["case_id"]} | {row["profile"]} | {row["method"]} | {outcome} | '
            f'{row["sim_s"]:.1f} | {fmt(row["first_request_difference_s"])} | '
            f'{fmt(row["first_physical_difference_s"])} | {stopped} | {row["no_valid_backup_steps"]} |')
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if args.figures:
        figures(rows, traces, events, args.methods, cfg, args.output, args.figure_profile)
    print(dict(key_rows=len(result), output=args.output.as_posix()), flush=True)


if __name__ == '__main__':
    main()
