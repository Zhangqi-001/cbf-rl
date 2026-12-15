"""Unchanged-metric analysis of the two parts of the full-start entry grid."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .adaptive_entry_benchmark import summarize
from .anchored_closed_loop import contrasts
from .anchored_closed_loop_analysis import raw
from .queue_application_check import verify_application


def percentile(values):
    if not values:
        return dict(samples=0, mean_ms=None, p95_ms=None, p99_ms=None, maximum_ms=None)
    return dict(samples=len(values), mean_ms=float(np.mean(values)),
        p95_ms=float(np.percentile(values, 95)), p99_ms=float(np.percentile(values, 99)),
        maximum_ms=float(np.max(values)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg, root, output = read(args.config), Path(args.root), Path(args.output)
    parts = ['full_start_integration_v1', 'full_start_remainder_v1']
    phases = [read(root/part/'completed.json') for part in parts]
    assert all(v['state'] == 'completed' for v in phases)
    assert all(read(root/part/'declaration.json')['config_sha256'] == sha(args.config) for part in parts)
    rows = [read(path) for part in parts for path in sorted((root/part).glob('*/*/rows/*.json'))]
    assert len(rows) == cfg['expected_episodes'] == sum(v['episodes'] for v in phases)
    identity = {(r['method'], r['profile'], r['case_id']) for r in rows}
    assert len(identity) == len(rows)
    assert identity == {(m, p, c['id']) for m in cfg['methods'] for p in cfg['profiles'] for c in cfg['cases']}
    result = summarize(rows, cfg)
    assert result['actual_physical_intervals'] == sum(v['actual_physical_intervals'] for v in phases)
    output.mkdir(parents=True, exist_ok=False)
    base = read(cfg['base_config'])
    events, contacts, episode_details, runtime_rows = [], [], [], []
    pooled_times = defaultdict(list)
    initial = {}
    physical = {}
    used_applied = 0
    for row in rows:
        records = raw(row)
        check = verify_application(records, base)
        assert check['maximum_accepted_application_error'] == 0.
        key = (row['case_id'], row['profile'])
        matrix = np.asarray([np.r_[r['state'], r['state_after'], r['physical_input']] for r in records])
        physical[key, row['method']] = matrix
        choices = [r['timing']['adaptive_entry'] for r in records]
        selected = [x for x in choices if x['selected']]
        initial[key, row['method']] = selected[0] if selected else None
        times = defaultdict(list)
        finite = 0
        for i, record in enumerate(records):
            t = record['timing']
            entry = t['adaptive_entry']
            handoff = t.get('adaptive_handoff', {})
            frontier = t.get('recovery_frontier', {})
            finite += bool(t['selected_finite'] or t['remaining_window_valid']
                or handoff.get('used') or frontier.get('used'))
            for name, source in [('measured_complete_chain', 'measured_complete_chain_wall_ms'),
                ('measured_controller', 'measured_controller_wall_ms'),
                ('measured_observation', 'measured_observation_ms'),
                ('common_clock_executor', 'executor_ms')]:
                times[name].append(t[source])
            if 'measured_policy_ms' in t:
                times['measured_policy'].append(t['measured_policy_ms'])
            times['entry_hook'].append(entry['hook_ms'])
            if entry['searched']:
                times['initial_candidate_build'].append(entry['candidate_build_ms'])
            if handoff.get('requested'):
                times['adaptive_handoff_hook'].append(handoff['hook_ms'])
            if handoff.get('candidate_build_ms', 0.) > 0:
                times['replan_candidate_build'].append(handoff['candidate_build_ms'])
            if (handoff.get('used') or frontier.get('used')) and i+1 < len(records):
                if records[i+1]['timing']['application_state_error'] <= base['stage3e_state_tolerance']:
                    used_applied += 1
            if entry['searched'] or handoff.get('new_plan') or handoff.get('original_release'):
                events.append(dict(case_id=row['case_id'], profile=row['profile'], method=row['method'],
                    tick=i, decision_s=record['t'], lawful_detected=entry['new_lawful_detection'] or
                    (row['first_lawful_detection_tick'] is not None and i >= row['first_lawful_detection_tick']),
                    state=record['state'], current_input=record['physical_input'],
                    scheduled_input=t['scheduled_action'], entry_search=entry['searched'],
                    entry_selected=entry['selected'], trigger=entry.get('trigger'),
                    legal_first_families=entry.get('lawful_first_families'),
                    first=entry.get('selected_first'), suffix=entry.get('selected_suffix'),
                    replan=handoff.get('new_plan', False), original_release=handoff.get('original_release', False),
                    handoff_reason=handoff.get('reason'), final_success=row['success'],
                    final_contact=row['geometric_contact'], final_timeout=row['timeout'], trace=row['trace']))
        for name, values in times.items():
            pooled_times[row['method'], name].extend(values)
            runtime_rows.append(dict(method=row['method'], case_id=row['case_id'], profile=row['profile'],
                component=name, **percentile(values)))
        near_rest = [i+1 for i, r in enumerate(records) if r['state_after'][3] < .02]
        details = dict(case_id=row['case_id'], profile=row['profile'], method=row['method'],
            map_group=row['map_group'], target_present=row['target_present'],
            success=row['success'], contact=row['geometric_contact'], timeout=row['timeout'],
            conservative_flag_only=row['collision_class'] == 'conservative_flag_only',
            unresolved_flag=row['collision_class'] == 'unresolved_flag',
            steps=row['steps'], first_lawful_detection_tick=row['first_lawful_detection_tick'],
            first_entry_tick=selected[0]['tick'] if selected else None,
            initial_plans=len(selected), searches=len([x for x in choices if x['searched']]),
            empty_searches=sum(x['searched'] and not x['selected'] for x in choices),
            first_near_rest_boundary_tick=near_rest[0] if near_rest else None,
            near_rest_s=len(near_rest)*base['dt'], waiting_s=row['waiting_s'],
            checked_finite_dispatches=finite, no_checked_finite_dispatches=len(records)-finite,
            best_effort_no_valid_backup_steps=row['no_valid_backup_steps'],
            last_initial_plan_tick=selected[-1]['tick'] if selected else None,
            trace=row['trace'], trace_sha256=row['trace_sha256'])
        episode_details.append(details)
        if row['collision']:
            last = records[-1]
            contacts.append(dict(details, collision_class=row['collision_class'],
                terminal_interval_start_s=last['t'], first_dynamic_contact_s=row['first_dynamic_contact_s'],
                terminal_state=last['state'], terminal_state_after=last['state_after'],
                terminal_input=last['physical_input'], terminal_scope=last['timing']['continuation_scope'],
                last_entry=next((v for v in reversed(events) if v['trace'] == row['trace'] and v['entry_selected']), None),
                terminal_target_before=last['actuation_segments'][0]['target_before_evaluator'],
                terminal_target_after=last['actuation_segments'][-1]['target_evaluator'],
                terminal_entry=last['timing']['adaptive_entry'],
                terminal_handoff=last['timing'].get('adaptive_handoff'),
                terminal_frontier=last['timing'].get('recovery_frontier')))
        # Avoid retaining the much larger complete raw traces in memory.
        del records
    prefix_errors, initial_parity = [], []
    entry_methods = [m for m in cfg['methods'] if m != 'detected_rule']
    for case in cfg['cases']:
        for profile in cfg['profiles']:
            key = case['id'], profile
            choices = [initial[key, m] for m in entry_methods]
            assert all(c is None for c in choices) or all(c is not None for c in choices)
            if choices[0] is not None:
                first = choices[0]
                for c in choices[1:]:
                    assert all(c[k] == first[k] for k in ['tick', 'selected_first_index', 'selected_suffix',
                        'selected_path', 'selected_controls', 'task_scores', 'first_indices'])
                n = first['tick']+1
            else:
                n = len(physical[key, 'detected_rule'])
            reference = physical[key, 'detected_rule'][:n]
            error = max(float(np.abs(physical[key, m][:n]-reference).max()) for m in entry_methods)
            assert error == 0.
            prefix_errors.append(error)
            initial_parity.append(dict(case_id=key[0], profile=profile, first_entry_tick=None
                if choices[0] is None else choices[0]['tick'], physical_intervals_compared=n,
                maximum_physical_error=error, initial_plan_identical=True))
    pairs = []
    lookup = {(r['case_id'], r['profile'], r['method']): r for r in rows}
    for a in rows:
        if a['method'] != cfg['primary']:
            continue
        for comparator in cfg['comparators']:
            b = lookup[a['case_id'], a['profile'], comparator]
            pairs.append(dict(case_id=a['case_id'], profile=a['profile'], map_group=a['map_group'],
                target_present=a['target_present'], method=a['method'], comparator=comparator,
                success_gained=a['success'] and not b['success'], success_lost=b['success'] and not a['success'],
                contact_added=a['geometric_contact'] and not b['geometric_contact'],
                contact_removed=b['geometric_contact'] and not a['geometric_contact'],
                primary_trace=a['trace'], baseline_trace=b['trace']))
    breakdown = []
    for field in ['target_present', 'family', 'profile']:
        for value in sorted({r[field] for r in rows}, key=str):
            for method in cfg['methods']:
                rr = [r for r in rows if r['method'] == method and r[field] == value]
                breakdown.append(dict(field=field, value=value, method=method, episodes=len(rr),
                    success=sum(r['success'] for r in rr), contact=sum(r['geometric_contact'] for r in rr),
                    timeout=sum(r['timeout'] for r in rr)))
    result.update(config_sha256=sha(args.config), parts=parts, maps=cfg['maps'],
        distinct_instances=len(cfg['cases']), profiles=len(cfg['profiles']),
        initial_entry_and_committed_prefix_error=max(prefix_errors),
        initial_plan_identical_pairs=len(initial_parity), new_plan_inputs_actually_applied=used_applied,
        extra_baseline_contrasts=[contrasts(rows, m, 'detected_rule') for m in entry_methods],
        collision_flag_events=len(contacts), contact_events=sum(r['geometric_contact'] for r in rows),
        unresolved_flag_events=sum(r['collision_class'] == 'unresolved_flag' for r in rows),
        source_sha256={__file__:sha(__file__)})
    metrics = []
    for method in cfg['methods']:
        rr = [r for r in rows if r['method'] == method]
        success = [r for r in rr if r['success']]
        dd = [d for d in episode_details if d['method'] == method]
        metrics.append(dict(method=method, mean_waiting_s=float(np.mean([r['waiting_s'] for r in rr])),
            mean_success_time_s=float(np.mean([r['sim_s'] for r in success])) if success else None,
            mean_tv_per_m=float(np.mean([r['tv_per_m'] for r in rr])),
            mean_intervention_energy=float(np.mean([r['intervention_energy'] for r in rr])),
            mean_accepted_reference_intervention_energy=float(np.mean([
                r['accepted_reference_intervention_energy'] for r in rr])),
            mean_best_effort_no_backup_steps=float(np.mean([r['no_valid_backup_steps'] for r in rr])),
            total_no_checked_finite_dispatches=sum(d['no_checked_finite_dispatches'] for d in dd),
            total_checked_finite_dispatches=sum(d['checked_finite_dispatches'] for d in dd),
            mean_no_checked_finite_dispatch_fraction=float(np.mean([
                d['no_checked_finite_dispatches']/d['steps'] for d in dd])),
            minimum_dynamic_gap=min((r['dense_min_dynamic_gap'] for r in rr
                if r['dense_min_dynamic_gap'] is not None), default=None),
            input_rate_violations=sum(r['physical_rate_violations'] for r in rr),
            common_clock_deadline_misses=sum(r['executor_deadline_misses'] for r in rr)))
    pooled = [dict(method=method, component=name, **percentile(values))
        for (method, name), values in sorted(pooled_times.items())]
    result.update(method_metrics=metrics, breakdown=breakdown, pooled_runtime=pooled)
    csv_write(output/'summary.csv', rows)
    csv_write(output/'method_counts.csv', result['methods'])
    csv_write(output/'method_metrics.csv', metrics)
    csv_write(output/'paired_outcomes.csv', pairs)
    csv_write(output/'breakdown.csv', breakdown)
    csv_write(output/'episode_details.csv', episode_details)
    csv_write(output/'entry_events.csv', events)
    csv_write(output/'runtime_by_episode.csv', runtime_rows)
    csv_write(output/'runtime_pooled.csv', pooled)
    csv_write(output/'initial_entry_parity.csv', initial_parity)
    save(output/'collision_events.json', contacts)
    save(output/'completed.json', result)
    print(dict(state='completed', episodes=len(rows), physical_intervals=result['actual_physical_intervals'],
        methods=result['methods'], gate=result['development_actor_gate_passed']), flush=True)


if __name__ == '__main__':
    main()
