"""Recompute Stage 4B evidence and plot the saved 620 single-request branches.

This is offline analysis: no simulator truth is passed to a policy, no policy is
updated, and all artifacts go to a new directory. Existing reports stay intact.
"""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from src.stage2b.motion import move_batch, rectangle_circle_gaps


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def csv_write(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_branch(root, candidate, cfg):
    folder = root / f'branch_outcomes/f2_620_target_10/action_{candidate}'
    path = folder / 'traces/f2_620_target_frozen_sac.jsonl.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream]
    row = read(folder / 'result.json')
    segments = [segment for record in records for segment in record['actuation_segments']]
    states = np.asarray([segment['state'] for segment in segments])
    controls = np.asarray([segment['action'] for segment in segments])
    starts = np.asarray([segment['target_before_evaluator'] for segment in segments])
    ends = np.asarray([segment['target_evaluator'] for segment in segments])
    # Exactly the existing dynamic contact audit's 101 samples per 20 ms segment.
    fractions = np.linspace(0, 1, 101)
    dense = move_batch(states[:, None, :], controls[:, None, :],
                       cfg['sub_dt'] * fractions[None, :], cfg['vmax'])
    targets = starts[:, None, :] + fractions[None, :, None] * (ends - starts)[:, None, :]
    gaps = rectangle_circle_gaps(dense, targets, cfg['target_radius'],
                                 cfg['vehicle_length'], cfg['vehicle_width'])
    times = np.asarray([record['t'] + j * cfg['sub_dt']
                        for record in records for j in range(len(record['actuation_segments']))])
    dense_times = times[:, None] + cfg['sub_dt'] * fractions[None, :]
    hits = np.argwhere(gaps <= 0)
    contact_time = float(dense_times[tuple(hits[0])]) if len(hits) else None
    assert np.isclose(gaps.min(), row['dense_min_dynamic_gap'], rtol=0, atol=1e-12)
    assert (contact_time is None) == (row['first_dynamic_contact_s'] is None)
    if contact_time is not None:
        assert abs(contact_time - row['first_dynamic_contact_s']) < 1e-10
    assert bool(len(hits)) == row['geometric_contact']
    boundary_stop = next((record['t'] + cfg['dt'] for record in records
                          if record['t'] > 1 and record['state_after'][3] == 0), None)
    result = dict(candidate=candidate, row=row, records=records, path=path,
                  events=read(folder / 'events/f2_620_target_frozen_sac.json'),
                  times=np.r_[times, times[-1] + cfg['sub_dt']],
                  states=np.vstack([states, dense[-1, -1]]),
                  targets=np.vstack([starts, ends[-1]]),
                  gaps=np.r_[gaps[:, 0], gaps[-1, -1]],
                  contact_time=contact_time, stop_boundary=boundary_stop)
    result['metrics'] = dict(candidate=candidate, success=row['success'],
        geometric_contact=row['geometric_contact'], simulation_s=row['sim_s'],
        min_geometric_gap_m=float(gaps.min()), first_contact_s=contact_time,
        first_zero_speed_boundary_s=boundary_stop,
        recorded_legacy_first_rest_s=row['first_rest_s'],
        first_detection_boundary_s=next((r['t'] + cfg['dt'] for r in records if r['detected_ever']), None),
        first_no_backup_observation_s=row['first_no_valid_backup_s'],
        changed_request_applied_steps=row['actually_applied_steps'],
        changed_request_applied_at_s=[r['t'] for r in records
            if r['applied_meta'].get('source') == 'planner' and r['applied_meta'].get('origin_tick') == 10])
    if boundary_stop is not None:
        stopped = result['times'] >= boundary_stop - 1e-10
        positions = result['states'][stopped, :2]
        result['metrics'].update(
            maximum_speed_after_stop_m_s=float(result['states'][stopped, 3].max()),
            displacement_after_stop_m=float(np.linalg.norm(positions - positions[0], axis=1).max()),
            stopped_time_before_contact_s=contact_time - boundary_stop if contact_time else None,
            geometric_gap_at_stop_m=float(result['gaps'][np.flatnonzero(stopped)[0]]))
    return result


def verify_saved_run(root, cfg, output):
    with (root / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    groups, identities = {}, set()
    for row in rows:
        key = row['evaluation_split'], row['profile'], row['method']
        identity = (*key, row['case_id'])
        assert identity not in identities
        identities.add(identity)
        assert int(row['policy_updates']) == 0
        group = groups.setdefault(key, dict(split=key[0], profile=key[1], method=key[2],
            n=0, success=0, geometric_contacts=0, risk_only=0, timeout=0))
        group['n'] += 1
        for dest, source in [('success', 'success'), ('geometric_contacts', 'geometric_contact'), ('timeout', 'timeout')]:
            group[dest] += row[source].lower() == 'true'
        group['risk_only'] += row['collision_class'] == 'conservative_flag_only'
    assert len(groups) == 32 and len(rows) == 3728
    for group in groups.values():
        assert group['n'] == (120 if group['split'] == 'independent' else 113)
        assert sum(group[key] for key in ['success', 'geometric_contacts', 'risk_only', 'timeout']) == group['n']
    csv_write(output / 'verified_aggregates.csv', list(groups.values()))
    branches, states = 0, 0
    shard_checks = []
    for path in sorted((root / 'recourse_data').glob('shard_*.npz')):
        with np.load(path, allow_pickle=False) as data:
            n = len(data['x'])
            assert data['x'].shape == (n, 96) and data['a'].shape == (n, 2)
            assert data['y'].shape == (n, 4) and n % 6 == 0
            assert np.isfinite(data['x']).all() and np.isfinite(data['y']).all()
            branches += n
            states += n // 6
        shard_checks.append(dict(path=path.as_posix(), branches=n, sha256=sha(path)))
    assert states == 20000 and branches == 120000
    models = []
    for name in ['plain_sac_matched', 'qcrac_sac']:
        path = root / 'models' / name
        run = read(path / 'run.json')
        assert run['status'] == 'completed' and run['device'] == 'cuda'
        assert run['physical_steps'] == 400000 and run['updates'] == 397952
        digest = sha(path / 'final_model.zip')
        assert {row['checkpoint_sha256'] for row in rows if row['method'] == name} == {digest}
        models.append(dict(method=name, physical_steps=run['physical_steps'], updates=run['updates'],
                           device=run['device'], wall_s=run['wall_s'], checkpoint_sha256=digest))
    return dict(states=states, branches=branches, data_shards=shard_checks, models=models,
                evaluation_episodes=len(rows), aggregates=list(groups.values()),
                independent_layouts=len({c['layout'] for c in cfg['stage4b_test_cases']}))


def rectangle(state, cfg):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = corners * [cfg['vehicle_length'] / 2, cfg['vehicle_width'] / 2]
    c, s = np.cos(state[2]), np.sin(state[2])
    return corners @ np.array([[c, s], [-s, c]]) + state[:2]


def save_figure(fig, output, name):
    fig.savefig(output / f'{name}.png', dpi=350, facecolor='white', bbox_inches='tight')
    fig.savefig(output / f'{name}.pdf', facecolor='white', bbox_inches='tight')
    plt.close(fig)


def make_figures(branches, cfg, output, gray=False):
    blue, orange, purple = ('#333333', '#888888', '#555555') if gray else ('#0072B2', '#D55E00', '#7B619C')
    original, failure = branches
    stop, contact = failure['stop_boundary'], failure['contact_time']
    suffix = '_grayscale' if gray else ''
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), layout='constrained')
    ax = axes[0, 0]
    for polygon in original['events']['polygons']:
        ax.add_patch(Polygon(polygon, facecolor='#dddddd', edgecolor='#999999', linewidth=.5))
    for data, color, style, label in zip(branches, [blue, orange], ['-', '--'],
            ['Request 0: success', 'Request 3: contact']):
        xy = data['states'][:, :2]
        ax.plot(xy[:, 0], xy[:, 1], style, color=color, lw=1.6, label=label)
    target = failure['targets']
    ax.plot(target[:, 0], target[:, 1], ':', color=purple, lw=1.3, label='Target (offline audit)')
    pose = failure['states'][-1]
    ax.add_patch(Polygon(rectangle(pose, cfg), facecolor=orange, alpha=.22, edgecolor=orange))
    goal = original['events']['goal']
    ax.scatter(*goal, marker='*', s=65, color='#333333', label='Goal', zorder=5)
    ax.set(xlim=(0, cfg['world'][0]), ylim=(0, cfg['world'][1]), aspect='equal',
           xlabel='x (m)', ylabel='y (m)', title='A  Single-request branches at 1.0 s')
    ax.legend(fontsize=7.8, loc='upper right')
    for data, color, style, label in zip(branches, [blue, orange], ['-', '--'],
            ['Request 0', 'Request 3']):
        axes[0, 1].plot(data['times'], data['states'][:, 3], style, color=color, lw=1.3, label=label)
        axes[1, 0].plot(data['times'], data['gaps'], style, color=color, lw=1.3, label=label)
    axes[0, 1].set(title='B  Actual vehicle speed', ylabel='Speed (m/s)', ylim=(-.08, cfg['vmax'] + .12))
    axes[0, 1].legend(loc='upper right', fontsize=8)
    axes[1, 0].set(title='C  Evaluator geometry (offline)', ylabel='Signed vehicle-target gap (m)')
    axes[1, 0].axhline(0, color='#333333', lw=.8)
    records = failure['records']
    check_time = [r['timing']['command_valid_from_s'] for r in records]
    for key, color, style, label in [('static', '#888888', ':', 'Static'),
            ('immediate', blue, '--', 'Immediate prefix'), ('full', orange, '-', 'Full finite window')]:
        values = [r['timing']['selected_margins'][key]
                  if not r['timing']['executor_deadline_miss'] else np.nan for r in records]
        axes[1, 1].step(check_time, values, where='post', color=color, ls=style, lw=1.2, label=label)
    axes[1, 1].set(title='D  Request 3: scheduled-command checks', ylabel='Finite-check margin (m)')
    axes[1, 1].axhline(0, color='#333333', lw=.8)
    axes[1, 1].legend(fontsize=7.6, loc='lower left')
    for ax in [axes[0, 1], axes[1, 0], axes[1, 1]]:
        ax.axvspan(stop, contact, facecolor='#eeeeee', zorder=-2)
        ax.axvline(stop, color='#777777', ls=':', lw=1)
        ax.axvline(contact, color=orange, ls='-.', lw=1)
        ax.set(xlabel='Time (s)', xlim=(0, original['times'][-1] + .25))
    axes[0, 1].text(stop + .25, 1.15, f'Stopped from {stop:.1f} s', fontsize=8, color='#555555')
    axes[1, 0].annotate(f'Contact at {contact:.3f} s', xy=(contact, 0),
        xytext=(11, 6.5), fontsize=8, arrowprops=dict(arrowstyle='-', color=orange), color=orange)
    save_figure(fig, output, 'case620_request_branches' + suffix)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), layout='constrained')
    ax = axes[0]
    after = failure['times'] >= stop - 1e-10
    xy = failure['targets'][after]
    ax.plot(xy[:, 0], xy[:, 1], ':', lw=1.4, color=purple, label='Moving target')
    ax.add_patch(Polygon(rectangle(pose, cfg), facecolor=orange, edgecolor=orange, alpha=.28,
                         label='Stationary vehicle'))
    for t, offset in zip([stop, 17., 20., contact], [(7, 7), (7, 3), (7, 4), (7, -14)]):
        point = np.array([np.interp(t, failure['times'], failure['targets'][:, j]) for j in range(2)])
        ax.add_patch(Circle(point, cfg['target_radius'], fill=False, edgecolor=purple, lw=1))
        ax.annotate(f'{t:.3f} s' if t == contact else f'{t:.1f} s', point,
                    xytext=offset, textcoords='offset points', fontsize=8)
    ax.set(aspect='equal', xlim=(3.4, 8.6), ylim=(8.2, 14.4), xlabel='x (m)', ylabel='y (m)',
           title='A  Target returns to the stopped vehicle')
    ax.legend(loc='lower right', fontsize=8)
    ax = axes[1]
    ax.plot(failure['times'][after], failure['gaps'][after], color=orange, lw=1.5,
            label='Geometric gap (offline)')
    ax.axhline(0, color='#333333', lw=.8)
    ax.axvline(contact, color=orange, ls='-.', lw=1)
    ax.scatter([contact], [0], marker='x', color=orange, s=35, zorder=5)
    ax.set(xlim=(stop - .1, failure['times'][-1] + .15), xlabel='Time (s)',
           ylabel='Signed vehicle-target gap (m)', title='B  Zero speed throughout this interval')
    ax.text(.04, .92, f'No vehicle displacement\n{contact-stop:.3f} s from stop boundary to contact',
            transform=ax.transAxes, ha='left', va='top', fontsize=8.5)
    ax.legend(loc='lower left', fontsize=8)
    save_figure(fig, output, 'case620_after_stop' + suffix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('results/stage4b_20261107'))
    parser.add_argument('--output', type=Path,
        default=Path('results/stage4b_20261107/followup_20261108_620'))
    parser.add_argument('--resume', action='store_true', help='Resume this script\'s incomplete output only.')
    args = parser.parse_args()
    if args.output.exists():
        assert args.resume and not (args.output / 'evidence.json').exists(), 'Choose a new output directory.'
    args.output.mkdir(parents=True, exist_ok=args.resume)
    cfg = read('configs/stage4b.json')
    verification = verify_saved_run(args.root, cfg, args.output)
    branches = [load_branch(args.root, candidate, cfg) for candidate in [0, 3]]
    original, failure = branches
    # Common exogenous target path must be identical over their common prefix.
    n = min(len(original['targets']), len(failure['targets']))
    assert np.array_equal(original['targets'][:n], failure['targets'][:n])
    assert failure['metrics']['maximum_speed_after_stop_m_s'] == 0
    assert failure['metrics']['displacement_after_stop_m'] == 0
    assert failure['metrics']['changed_request_applied_steps'] == 1
    physical, constraints = [], []
    for data in branches:
        for t, state, target, gap in zip(data['times'], data['states'], data['targets'], data['gaps']):
            physical.append(dict(candidate=data['candidate'], time_s=float(t), x_m=state[0], y_m=state[1],
                yaw_rad=state[2], speed_m_s=state[3], evaluator_target_x_m=target[0],
                evaluator_target_y_m=target[1], geometric_gap_m=gap))
        for r in data['records']:
            timing = r['timing']
            constraints.append(dict(candidate=data['candidate'], observation_s=r['t'],
                scheduled_valid_from_s=timing['command_valid_from_s'],
                scheduled_scope=timing['continuation_scope'],
                selected_static_margin_m=timing['selected_margins']['static'],
                selected_full_margin_m=timing['selected_margins']['full'],
                selected_immediate_margin_m=timing['selected_margins']['immediate'],
                executor_deadline_miss=timing['executor_deadline_miss'],
                actual_acceleration_m_s2=r['physical_input'][0], actual_curvature_per_m=r['physical_input'][1],
                actual_origin_tick=r['applied_meta'].get('origin_tick'),
                actual_source=r['applied_meta'].get('source', 'initial_hold')))
    csv_write(args.output / 'physical_timeline.csv', physical)
    csv_write(args.output / 'constraint_timeline.csv', constraints)
    scores = []
    for candidate in range(6):
        r = read(args.root / f'branch_outcomes/f2_620_target_10/action_{candidate}/result.json')
        p, w, c, v = r['finite_model_label']
        scores.append(dict(candidate=candidate, success=r['success'], geometric_contact=r['geometric_contact'],
            finite_model_score=.4*p*(.4*w+.6*c)+1.2*v, learned_score=r['predicted_score'],
            prefix_label=p, window_label=w, continuation_label=c, task_label=v))
    csv_write(args.output / 'candidate_scores.csv', scores)
    assert max(scores, key=lambda r: r['finite_model_score'])['candidate'] == 3
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.labelsize': 9, 'axes.titlesize': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'savefig.pad_inches': .08})
    for gray in [False, True]:
        make_figures(branches, cfg, args.output, gray)
    paths = [Path(__file__), Path('configs/stage4b.json'), args.root / 'summary.csv',
             args.root / 'branch_outcomes/definition.json']
    for data in branches:
        paths.extend([data['path'], data['path'].parents[1] / 'result.json',
                      data['path'].parents[1] / 'events/f2_620_target_frozen_sac.json'])
    result = dict(created_at=datetime.now(timezone.utc).isoformat(), stage='stage4b_followup',
        new_policy_updates=0, new_training_physical_steps=0, new_simulation_episodes=0,
        interpretation='Saved real closed-loop branches; original frozen requests resume after the single change.',
        reference_request_tick=10, request_observation_s=1., branches=[d['metrics'] for d in branches],
        geometry_sampling_interval_s=cfg['sub_dt']/100,
        margin_time_semantics='Scheduled checks at command_valid_from_s; physical states at their own timestamps.',
        stop_time_semantics='First logged state_after with exactly zero speed after t=1 s, at t+dt.',
        evaluator_truth_usage='Offline geometry audit and plots only.',
        independent_test_reselected=False, original_assets_modified=False,
        verification=verification, inputs_sha256={p.as_posix(): sha(p) for p in paths})
    save(args.output / 'evidence.json', result)
    save(args.output / 'output_hashes.json', {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()})
    print(json.dumps(dict(output=str(args.output), branches=result['branches'],
                         states=verification['states'], evaluation_episodes=verification['evaluation_episodes']), ensure_ascii=False))


if __name__ == '__main__':
    main()
