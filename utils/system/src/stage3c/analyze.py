"""Recompute formal metrics, first-loss causes and paired outcomes from traces."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.stage3a.analyze import csv_write
from src.stage2b.motion import move_batch
from src.unstructured_v1.geometry import GridGraph, Map
from src.stage3a import native
from .occupancy import AbsoluteOccupancy

ROOT = Path('results/stage3c_20261105')
METHODS = ['sac_old_filter', 'sac_handover_filter', 'sac_backup_cbf']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def trace(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def transition_cause(previous, current, graph, cfg):
    origin = round(current['t']/cfg['dt'])
    last = np.array(previous['action'])
    controls = np.array(previous['planned_controls'])
    state = np.array(current['state'])
    expected = np.array(previous['planned_states'][1])
    error = state-expected
    error[2] = (error[2]+np.pi)%(2*np.pi)-np.pi
    path = [state.copy()]
    rate = np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt']
    for step in range(len(controls)):
        desired = controls[step+1] if step+1 < len(controls) else np.array([cfg['amin'], 0.])
        action = np.clip(desired, np.maximum([cfg['amin'], -cfg['kmax']], last-rate),
                         np.minimum([cfg['amax'], cfg['kmax']], last+rate))
        state = move_batch(state, action, cfg['dt'], cfg['vmax'])
        path.append(state.copy())
        last = action
    path = np.array(path)
    radius = .5*np.hypot(cfg['vehicle_length'], cfg['vehicle_width'])
    static = (native.clearance(graph.map, path[:, :2]) if native.lib is not None else graph.map.clearance(path[:, :2]))-radius-cfg['safety_margin']
    occupancy = AbsoluteOccupancy(graph, cfg)
    occupancy.update(SimpleNamespace(tick=origin-1, active=np.array(previous['active_support_edges'], int)))
    occupancy.update(SimpleNamespace(tick=origin, active=np.array(current['active_support_edges'], int)))
    dynamic = np.full(len(path), 100.)
    for step, point in enumerate(path[:, :2]):
        tree = occupancy.tree(origin+step)
        if tree is not None:
            dynamic[step] = tree.query(point)[0]-radius-cfg['target_radius']-cfg['initial_cell_radius']-cfg['safety_margin']
    v = path[:, 3].max()
    vt = cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])
    adjusted = np.c_[static-v*cfg['dt']/2,
        np.where(dynamic > 90, dynamic, dynamic-(v+vt)*cfg['dt']/2)]
    bad = np.argwhere(adjusted < -1e-6)
    if np.max(np.abs(error)) > 1e-6:
        cause = 'execution_deviation'
    elif occupancy.audit['unexpected_current_edges']:
        cause = 'support_expansion'
    elif np.all(adjusted[:-1] >= -1e-6) and adjusted[-1, 1] < -1e-6:
        cause = 'new_window_tail_dynamic'
    elif len(bad):
        cause = 'overlap_or_candidate_loss'
    else:
        cause = 'library_reconstruction_or_tolerance'
    return dict(t=current['t'], cause=cause, first_bad_tau=float(bad[0, 0]*cfg['dt']) if len(bad) else None,
        first_bad_channel=['static', 'dynamic'][int(bad[0, 1])] if len(bad) else None,
        old_suffix_overlap_margin=float(adjusted[:-1].min()), new_tail_static_margin=float(adjusted[-1, 0]),
        new_tail_dynamic_margin=float(adjusted[-1, 1]), state_prediction_error=float(np.max(np.abs(error))),
        current_support_expansion_edges=occupancy.audit['unexpected_current_edges'],
        first_detection=bool(current['update'].get('first_detection')), current_all_plans=current['valid_plans'])


def main():
    assert read(ROOT/'all_batches_finished.json')['status'] == 'completed'
    cfg = read('configs/stage3c.json')
    rows = []
    timing = defaultdict(list)
    controls = {}
    audit = []
    transitions = []
    graphs = {}
    for phase in ['regression', 'fresh', 'exploration']:
        assert read(ROOT/phase/'batch_status.json')['status'] == 'completed'
        for path in sorted((ROOT/phase).glob('*/rows/*.json')):
            row = read(path)
            folder = path.parent.parent
            name = f'{row["case_id"]}_{row["method"]}'
            source = folder/'traces'/f'{name}.jsonl.gz'
            data = trace(source)
            assert len(data) == row['steps']
            action = np.array([z['action'] for z in data])
            timing[(row['split'], row['method'])] += [z['online_ms'] for z in data]
            controls[(row['split'], row['case_id'], row['method'])] = action
            row['trace'] = source.as_posix()
            row['provenance'] = (folder/'provenance.json').as_posix()
            row['mean_action_error'] = float(np.linalg.norm((action-np.array([z['nominal'] for z in data]))/[3.5, 1.3], axis=1).mean())
            row['qp_solution_steps'] = sum(z.get('cbf_attempted', False) and not z.get('cbf_fallback', True) for z in data)
            key = row['seed']//2
            losses = [i for i in range(1, len(data)) if data[i-1]['finite_recovery_valid'] and not data[i]['valid_plans']]
            if losses:
                if key not in graphs:
                    meta = read(folder/'events'/f'{name}.json')
                    graphs[key] = GridGraph(Map(meta['polygons'], cfg['world']), cfg['target_grid'], cfg['target_radius']+cfg['initial_cell_radius'])
                for i in losses:
                    event = transition_cause(data[i-1], data[i], graphs[key], cfg)
                    event.update(case_id=row['case_id'], method=row['method'], split=row['split'])
                    transitions.append(event)
            enforced = [z for z in data if z.get('cbf_enforced')]
            static_residual = min((z.get('cbf_static_residual', -1e9) for z in enforced), default=None)
            deviations = [float(np.max(np.abs(np.array(z['action'])-np.array(z['planned_controls'][0])))) for z in data]
            assert max(deviations) < 1e-12
            assert static_residual is None or static_residual >= -1.01e-8
            audit.append(dict(case_id=row['case_id'], method=row['method'], split=row['split'],
                cbf_enforced_steps=len(enforced), minimum_static_cbf_residual=static_residual,
                maximum_selected_executed_action_error=max(deviations),
                joint_invariant_steps=row['invariant_valid_steps'], static_backup_steps=row['static_backup_valid_steps']))
            rows.append(row)
    assert len(rows) == 282, len(rows)
    paired = []
    splits = ['regression_development', 'regression_stage3a', 'prior_fresh', 'stage3c_fresh', 'exploration']
    for split in splits:
        cases = sorted({r['case_id'] for r in rows if r['split'] == split})
        for case in cases:
            horizon = min(len(controls[(split, case, method)]) for method in METHODS)
            for row in [r for r in rows if r['split'] == split and r['case_id'] == case]:
                u = controls[(split, case, row['method'])][:horizon]
                row['common_prefix_tv'] = float(np.linalg.norm(np.diff(np.r_[np.zeros((1, 2)), u], axis=0)/[3.5, 1.3], axis=1).sum())
        for reference, candidate in [(METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])]:
            a = {r['case_id']: r for r in rows if (r['split'], r['method']) == (split, reference)}
            b = {r['case_id']: r for r in rows if (r['split'], r['method']) == (split, candidate)}
            common = [case for case in cases if a[case]['success'] and b[case]['success']]
            paired.append(dict(split=split, reference=reference, candidate=candidate,
                gained_success=[c for c in cases if not a[c]['success'] and b[c]['success']],
                lost_success=[c for c in cases if a[c]['success'] and not b[c]['success']],
                removed_flags=[c for c in cases if a[c]['collision'] and not b[c]['collision']],
                new_flags=[c for c in cases if not a[c]['collision'] and b[c]['collision']],
                common_success=len(common), common_success_time_delta_s=float(np.mean([b[c]['travel_time_s']-a[c]['travel_time_s'] for c in common])) if common else None))
    aggregate = []
    sums = ['collision', 'geometric_contact', 'static_geometric_contact', 'dynamic_geometric_contact', 'timeout', 'steps',
        'static_backup_valid_steps', 'static_backup_loss_transitions', 'invariant_valid_steps', 'invariant_loss_transitions',
        'finite_invalid_steps', 'finite_loss_transitions', 'cbf_attempts', 'cbf_enforced_steps', 'invariant_cbf_steps',
        'static_cbf_steps', 'finite_dynamic_cbf_steps', 'qp_calls', 'qp_solution_steps', 'qp_infeasible_steps',
        'qp_numerical_failure_steps', 'qp_nonlinear_rejections', 'constraint_slack', 'unexpected_support_edges',
        'overlap_new_edges', 'overlap_queries', 'discarded_stale_backup_steps', 'certified_collision_flags',
        'finite_certified_collision_flags', 'static_contact_with_valid_backup', 'truth_exclusions', 'rate_violation_steps', 'over100_steps']
    for split in splits:
        for method in METHODS:
            group = [r for r in rows if (r['split'], r['method']) == (split, method)]
            values = timing[(split, method)]
            item = dict(split=split, method=method, n=len(group), success=sum(r['success'] for r in group),
                stalled_episodes=sum(r['stall_steps'] > 0 for r in group),
                initial_finite_valid=sum(r['initial_finite_valid'] for r in group),
                initial_static_backup_valid=sum(r['initial_static_backup_valid'] for r in group),
                initial_invariant_valid=sum(r['initial_invariant_valid'] for r in group),
                mean_online_ms=float(np.mean(values)), p95_online_ms=float(np.percentile(values, 95)),
                mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),
                mean_action_error=float(np.mean([r['mean_action_error'] for r in group])),
                mean_common_prefix_tv=float(np.mean([r['common_prefix_tv'] for r in group])),
                mean_tv_per_second=float(np.mean([r['tv_per_second'] for r in group])),
                mean_success_time_s=float(np.mean([r['travel_time_s'] for r in group if r['success']])) if any(r['success'] for r in group) else None)
            item.update({field: sum(r[field] for r in group) for field in sums})
            item['over100_fraction'] = item['over100_steps']/item['steps']
            item['loss_causes'] = dict(Counter(e['cause'] for e in transitions if (e['split'], e['method']) == (split, method)))
            aggregate.append(item)
    parity = []
    for row in rows:
        if row['method'] != METHODS[0] or row['split'] not in splits[:3]:
            continue
        old_split = 'fresh' if row['split'] == 'prior_fresh' else row['split']
        old = trace(Path('results/stage3b_20261105/evaluation')/old_split/'base_sac_reference/traces'/f'{row["case_id"]}_base_sac_reference.jsonl.gz')
        new = controls[(row['split'], row['case_id'], row['method'])]
        error = float(np.abs(new-np.array([z['action'] for z in old])).max()) if len(new) == len(old) else None
        parity.append(dict(case_id=row['case_id'], same_steps=len(new) == len(old), action_error=error))
    preserved = read(ROOT/'previous_stage_preservation.json')
    changed = [p for p, h in preserved.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
    assert not changed, changed
    save(ROOT/'previous_stage_preservation_verified.json', dict(checked_files=len(preserved), all_unchanged=True))
    save(ROOT/'old_baseline_parity.json', dict(n=len(parity), all_same=all(p['same_steps'] and p['action_error'] < 1e-8 for p in parity), cases=parity))
    csv_write(ROOT/'summary.csv', sorted(rows, key=lambda r: (r['split'], r['case_id'], r['method'])))
    csv_write(ROOT/'aggregate.csv', [{k: v for k, v in r.items() if k != 'loss_causes'} for r in aggregate])
    save(ROOT/'aggregate.json', aggregate)
    save(ROOT/'paired_comparisons.json', paired)
    save(ROOT/'window_loss_events.json', transitions)
    save(ROOT/'cbf_execution_audit.json', audit)
    save(ROOT/'analysis_finished.json', dict(deterministic_episodes=264, stochastic_episodes=18,
        total_episodes=len(rows), control_steps=sum(r['steps'] for r in rows), policy_updates=0))
    print(json.dumps(dict(episodes=len(rows), aggregate=aggregate, baseline_parity=all(p['same_steps'] and p['action_error'] < 1e-8 for p in parity))))


if __name__ == '__main__':
    main()
