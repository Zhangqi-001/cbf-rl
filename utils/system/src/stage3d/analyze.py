"""Trace-based aggregation and all-configuration paired comparisons."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('results/stage3d_20261105')
METHODS = ['stage3c_handover_reference', 'dynamic_terminal_handover', 'dynamic_terminal_sampled_cbf']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def csv_write(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = read('configs/stage3d.json')
    specs = []
    for phase in ['regression', 'fresh', 'exploration']:
        for path in Path('results/stage3c_20261105', phase).glob('*/rows/*_sac_handover_filter.json'):
            row = read(path)
            row['original_method'] = row['method']
            row['method'] = METHODS[0]
            row['evaluation_phase'] = 'exploration' if phase == 'exploration' else 'formal'
            specs.append((path, row, True))
    assert sum(z[1]['evaluation_phase'] == 'formal' for z in specs) == 88
    for phase in ['formal', 'exploration', 'latency']:
        folder = ROOT/('latency_v3' if phase == 'latency' else phase)
        assert read(folder/'batch_status.json')['status'] == 'completed'
        for path in folder.glob('*/rows/*.json'):
            row = read(path)
            row['evaluation_phase'] = phase
            specs.append((path, row, False))
    rows, timings, chains, cpu, actions = [], defaultdict(list), defaultdict(list), defaultdict(list), {}
    execution, events = [], []
    reference_provenance = {}
    for path, row, reused in sorted(specs, key=lambda x: x[0].as_posix()):
        original = row.get('original_method', row['method'])
        folder = path.parent.parent
        name = f'{row["case_id"]}_{original}'
        source = folder/'traces'/f'{name}.jsonl.gz'
        tr = trace(source)
        assert len(tr) == row['steps']
        provenance = folder/'provenance.json'
        prov = read(provenance)
        assert prov['checkpoint_sha256'] == '7c97767ad720aa3fb567939790b957d77165ee0dc4b217625d6419a5c01793f2'
        assert prov['policy_updates'] == 0
        if reused:
            old_cfg = read(folder/'config.json')
            keys = ['dt', 'sub_dt', 'world', 'vehicle_length', 'vehicle_width', 'vmax', 'amin', 'amax',
                    'kmax', 'a_rate', 'k_rate', 'safety_margin', 'sensor_range', 'target_radius',
                    'target_grid', 'target_max_turn_deg', 'target_period_steps', 'initial_cell_radius',
                    'max_steps', 'goal_radius', 'stage3c_checkpoint']
            assert all(cfg[k] == old_cfg[k] for k in keys)
            for file, digest in prov['source_sha256'].items():
                if not file.startswith('src/stage3c/'):
                    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file
            reference_provenance[provenance.as_posix()] = hashlib.sha256(provenance.read_bytes()).hexdigest()
        phase, method = row['evaluation_phase'], row['method']
        keys = [(phase, 'all', method), (phase, row['split'], method)]
        for key in keys:
            timings[key].extend(z['online_ms'] for z in tr)
            chains[key].extend(z['algorithm_chain_ms']+z.get('delay_recheck_ms', 0.) for z in tr)
            cpu[key].extend(z['cpu_ms'] for z in tr)
        row.update(trace=source.as_posix(), provenance=provenance.as_posix(), source_row=path.as_posix(), reused_stage3c=reused,
            terminal_valid_steps=sum(z.get('dynamic_terminal_pass', z.get('invariant_backup_valid', False)) for z in tr),
            persistent_certified_steps=sum(z.get('executed_persistent_certified', z.get('invariant_backup_valid', False)) for z in tr),
            qp_solution_steps=sum(z.get('cbf_attempted', False) and not z.get('cbf_fallback', True) for z in tr),
            minimum_support_edges=min(len(z['active_support_edges']) for z in tr),
            first_absence_s=next((z['t'] for z in tr if not z['active_support_edges']), None),
            minimum_static_backup_margin=min(z.get('static_backup_margin', 100.) for z in tr),
            information_maneuver_steps=sum(z.get('selection') == 'uncertified_information_maneuver' for z in tr),
            first_uncertified_information_s=next((z['t'] for z in tr if z.get('selection') == 'uncertified_information_maneuver'), None),
            mean_chain_ms=float(np.mean([z['algorithm_chain_ms']+z.get('delay_recheck_ms', 0.) for z in tr])),
            p95_chain_ms=float(np.percentile([z['algorithm_chain_ms']+z.get('delay_recheck_ms', 0.) for z in tr], 95)),
            chain_over100_steps=sum(z['algorithm_chain_ms']+z.get('delay_recheck_ms', 0.) > 100 for z in tr),
            cache_geometry_hits=max(z.get('occupancy_audit', {}).get('geometry_cache_hits', 0) for z in tr))
        row['mean_proposal_ms'] = float(np.mean([z.get('proposal_ms', 0.) for z in tr]))
        for field in ['preparation_ms', 'support_ms', 'rollout_ms', 'distance_ms', 'safety_compute_ms', 'policy_ms', 'observation_ms']:
            row['mean_'+field] = float(np.mean([z.get(field, 0.) for z in tr]))
        modes = Counter(z.get('execution_mode', 'legacy_uncovered') for z in tr)
        row['execution_modes'] = dict(modes)
        if phase != 'latency':
            deviation = max(float(np.max(np.abs(np.array(z['action'])-np.array(z['planned_controls'][0])))) for z in tr)
            assert deviation < 1e-12
            assert not any(z.get('executed_persistent_certified') and
                (z['strict_prefix_margin'] < 0 or not z['strict_terminal_rest'] or z['terminal_margin'] < 0) for z in tr)
            accepted = [z for z in tr if z.get('cbf_enforced')]
            residual = min((z['cbf_static_residual'] for z in accepted), default=None)
            assert residual is None or residual >= -1.01e-8
            execution.append(dict(case_id=row['case_id'], method=method, phase=phase,
                action_error=deviation, static_cbf_min_residual=residual,
                strict_persistent_steps=row['persistent_certified_steps']))
        if row['collision'] or row['timeout']:
            z = tr[-1]
            events.append(dict(case_id=row['case_id'], method=method, phase=phase,
                collision_class=row['collision_class'], success=row['success'], timeout=row['timeout'],
                final_state=z['state_after'], final_goal_distance=float(np.linalg.norm(np.array(z['state_after'])[:2]-read(folder/'events'/f'{name}.json')['goal'])),
                first_reveal_s=row['first_reveal_s'], min_support=row['minimum_support_edges'],
                finite_invalid_steps=row['finite_invalid_steps'], information_maneuver_steps=row['information_maneuver_steps'],
                first_information_s=row['first_uncertified_information_s'], terminal_margin=z.get('terminal_margin'),
                final_speed=z['state_after'][3], final_selection=z.get('selection'), trace=source.as_posix()))
        actions[(phase, row['case_id'], method)] = np.array([z['action'] for z in tr])
        rows.append(row)
    paired = []
    for phase in ['formal', 'exploration']:
        cases = sorted({r['case_id'] for r in rows if r['evaluation_phase'] == phase})
        for case in cases:
            groups = [r for r in rows if (r['evaluation_phase'], r['case_id']) == (phase, case)]
            assert len(groups) == 3
            prefix = min(r['steps'] for r in groups)
            for row in groups:
                u = actions[(phase, case, row['method'])][:prefix]
                row['common_prefix_tv'] = float(np.linalg.norm(np.diff(np.r_[np.zeros((1, 2)), u], axis=0)/[3.5, 1.3], axis=1).sum())
        for split in ['all']+sorted({r['split'] for r in rows if r['evaluation_phase'] == phase}):
            for reference, candidate in [(METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])]:
                get = lambda m: {r['case_id']: r for r in rows if r['evaluation_phase'] == phase and r['method'] == m and (split == 'all' or r['split'] == split)}
                a, b = get(reference), get(candidate)
                assert a.keys() == b.keys()
                common = [k for k in a if a[k]['success'] and b[k]['success']]
                paired.append(dict(phase=phase, split=split, reference=reference, candidate=candidate,
                    n=len(a), gained_success=[k for k in a if not a[k]['success'] and b[k]['success']],
                    lost_success=[k for k in a if a[k]['success'] and not b[k]['success']],
                    new_flags=[k for k in a if not a[k]['collision'] and b[k]['collision']],
                    removed_flags=[k for k in a if a[k]['collision'] and not b[k]['collision']],
                    common_success_n=len(common), common_success_time_delta_s=float(np.mean([b[k]['travel_time_s']-a[k]['travel_time_s'] for k in common])) if common else None))
    sums = ['collision', 'geometric_contact', 'static_geometric_contact', 'dynamic_geometric_contact', 'timeout', 'steps',
            'static_backup_valid_steps', 'persistent_certified_steps', 'terminal_valid_steps', 'static_backup_loss_transitions',
            'finite_invalid_steps', 'invariant_loss_transitions', 'finite_loss_transitions', 'cbf_attempts', 'cbf_enforced_steps',
            'invariant_cbf_steps', 'static_cbf_steps', 'finite_dynamic_cbf_steps', 'qp_calls', 'qp_solution_steps',
            'qp_infeasible_steps', 'qp_numerical_failure_steps', 'qp_nonlinear_rejections', 'constraint_slack',
            'unexpected_support_edges', 'overlap_new_edges', 'discarded_stale_backup_steps', 'certified_collision_flags',
            'truth_exclusions', 'rate_violation_steps', 'over100_steps', 'chain_over100_steps', 'information_maneuver_steps',
            'delay_accepted_steps', 'delay_hold_steps', 'delay_deadline_miss_steps', 'delay_busy_steps', 'delay_decision_steps']
    aggregate = []
    for phase in ['formal', 'exploration', 'latency']:
        for split in ['all']+sorted({r['split'] for r in rows if r['evaluation_phase'] == phase}):
            for method in METHODS:
                group = [r for r in rows if r['evaluation_phase'] == phase and r['method'] == method and (split == 'all' or r['split'] == split)]
                if not group:
                    continue
                key = phase, split, method
                item = dict(phase=phase, split=split, method=method, n=len(group), success=sum(r['success'] for r in group),
                    stalled_episodes=sum(r['stall_steps'] > 0 for r in group),
                    mean_online_ms=float(np.mean(timings[key])), p95_online_ms=float(np.percentile(timings[key], 95)),
                    mean_chain_ms=float(np.mean(chains[key])), p95_chain_ms=float(np.percentile(chains[key], 95)),
                    mean_cpu_ms=float(np.mean(cpu[key])), mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),
                    mean_intervention=float(np.mean([r['mean_intervention'] for r in group])),
                    mean_tv_per_second=float(np.mean([r['tv_per_second'] for r in group])),
                    mean_common_prefix_tv=float(np.mean([r['common_prefix_tv'] for r in group])) if phase != 'latency' else None,
                    mean_success_time_s=float(np.mean([r['travel_time_s'] for r in group if r['success']])) if any(r['success'] for r in group) else None,
                    minimum_dynamic_gap_m=min((r['dense_min_dynamic_gap'] for r in group if r['dense_min_dynamic_gap'] is not None), default=None),
                    absence_episodes=sum(r['first_absence_s'] is not None for r in group),
                    minimum_support_edges=min(r['minimum_support_edges'] for r in group))
                item.update({field: sum(r.get(field, 0) for r in group) for field in sums})
                for field in ['mean_preparation_ms', 'mean_support_ms', 'mean_rollout_ms', 'mean_distance_ms', 'mean_safety_compute_ms', 'mean_policy_ms', 'mean_observation_ms', 'mean_proposal_ms']:
                    item[field] = sum(r[field]*r['steps'] for r in group)/item['steps']
                item['over100_fraction'] = item['over100_steps']/item['steps']
                item['chain_over100_fraction'] = item['chain_over100_steps']/item['steps']
                aggregate.append(item)
    preserved = read(ROOT/'previous_stage_preservation.json')
    changed = [p for p, h in preserved.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
    assert not changed, changed
    save(ROOT/'previous_stage_preservation_verified.json', dict(checked_files=len(preserved), all_unchanged=True))
    save(ROOT/'reference_reuse.json', dict(method=METHODS[0], formal=88, exploration=6,
        source_root='results/stage3c_20261105', matching_plant_and_information_parameters=True,
        unchanged_checkpoint=True, provenance_sha256=reference_provenance))
    csv_write(ROOT/'summary.csv', sorted(rows, key=lambda r: (r['evaluation_phase'], r['case_id'], r['method'])))
    csv_write(ROOT/'aggregate.csv', aggregate)
    save(ROOT/'aggregate.json', aggregate)
    save(ROOT/'paired_comparisons.json', paired)
    save(ROOT/'execution_audit.json', execution)
    save(ROOT/'failure_events.json', events)
    totals = dict(new_episodes=sum(not r['reused_stage3c'] for r in rows),
        reused_episodes=sum(r['reused_stage3c'] for r in rows),
        new_control_steps=sum(r['steps'] for r in rows if not r['reused_stage3c']),
        compared_control_steps=sum(r['steps'] for r in rows), policy_updates=0,
        phases={phase: sum(r['evaluation_phase'] == phase and not r['reused_stage3c'] for r in rows) for phase in ['formal', 'exploration', 'latency']})
    save(ROOT/'analysis_finished.json', totals)
    print(json.dumps(totals))
    print(json.dumps([r for r in aggregate if r['split'] == 'all']))


if __name__ == '__main__':
    main()
