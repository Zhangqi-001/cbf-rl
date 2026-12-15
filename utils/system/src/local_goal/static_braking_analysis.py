"""Paired actual-versus-inherited analysis for the static fallback guard."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .option_handoff_analysis import trajectory_clearance
from .multifuture_analysis import bootstrap, physical_error
from .route_option_analysis import raw_trace


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root, out = Path(args.root), Path(args.output)
    cfg = read(args.config)
    base_cfg = read(cfg['base_config'])
    done = read(root/'evaluation_v1/completed.json')
    assert done['state'] == 'completed' and done['episodes'] == 128
    out.mkdir(parents=True, exist_ok=False)
    new_rows = [read(p) for p in (root/'evaluation_v1').glob('*/*/*/rows/*.json')]
    old_rows = [r for r in read('results/local_handoff_calibration_20261109/analysis_v1/rows.json')
        if r['method'] == 'base_sac']
    assert len(new_rows) == len(old_rows) == 128
    old_index = {(r['cohort'], r['case_id'], r['profile']): r for r in old_rows}
    rows, events, guard_rows, timing, changes = [], [], [], [], []
    trace_manifest = {}
    for row in new_rows:
        old = old_index[row['cohort'], row['case_id'], row['profile']]
        assert all(row[k] == old[k] for k in ['seed', 'dynamic_seed', 'geometry_sha256',
            'latency_sha256', 'checkpoint_sha256'])
        assert row['physical_rate_violations'] == row['truth_exclusions'] == 0
        assert row['application_check']['maximum_accepted_application_error'] < 1e-7
        for r in [old, row]:
            assert sha(r['trace']) == r['trace_sha256']
            trace_manifest[r['trace']] = r['trace_sha256']
        new_records, old_records = raw_trace(row), raw_trace(old)
        row.update(trajectory_clearance(row, base_cfg, new_records))
        old = dict(old, physical_run_this_iteration=False, reused_reference=True,
            guard_changes=0, guard_scheduled=0)
        row.update(physical_run_this_iteration=True, reused_reference=False)
        if not row['guard_changes']:
            assert physical_error(new_records, old_records) == 0
        if any(row[k] != old[k] for k in ['success', 'geometric_contact', 'timeout', 'collision_class']):
            changes.append(dict(case_id=row['case_id'], cohort=row['cohort'], profile=row['profile'],
                baseline={k: old[k] for k in ['success', 'geometric_contact', 'timeout', 'collision_class']},
                guard={k: row[k] for k in ['success', 'geometric_contact', 'timeout', 'collision_class']},
                first_guard_s=row['guard_first_change_s'], baseline_trace=old['trace'], guard_trace=row['trace']))
        for r, records in [(old, old_records), (row, new_records)]:
            r['static_contact'] = bool(r['geometric_contact'] and r['whole_static_sampled_lower_m'] < 0)
            r['dynamic_contact'] = bool(r['geometric_contact'] and r['first_dynamic_contact_s'] is not None)
            durations = [q['timing']['measured_complete_chain_wall_ms'] for q in records]
            timing.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'],
                p95_ms=float(np.percentile(durations, 95)), p99_ms=float(np.percentile(durations, 99)),
                over100_fraction=float(np.mean(np.asarray(durations) > 100)),
                inherited_timing=r['method'] == 'base_sac', full_async_revalidated=False))
            previous_guard = previous_finite = False
            for before, after in zip(records, records[1:]):
                if after['timing']['application_state_error'] <= base_cfg['stage3e_state_tolerance']:
                    previous_guard = before['timing'].get('static_braking_guard', {}).get('scheduled_guard', False)
                    previous_finite = before['timing']['selected_finite']
            if r['geometric_contact']:
                last = records[-1]
                events.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'],
                    contact_interval_start_s=last['t'], speed_before=last['state'][3], speed_after=last['state_after'][3],
                    static_contact=r['static_contact'], dynamic_contact=r['dynamic_contact'],
                    actual_input=last['physical_input'], actual_input_metadata=last['applied_meta'],
                    actual_input_previous_boundary_finite=previous_finite,
                    actual_input_from_guard=previous_guard, trace=r['trace']))
            if r['method'] == 'static_guard':
                for q in records:
                    status = q['timing']['static_braking_guard']
                    if status['checked']:
                        guard_rows.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'],
                            tick=round(q['t']/base_cfg['dt']), **status,
                            executor_deadline_miss=q['timing']['executor_deadline_miss'],
                            planner_accepted=q['timing']['planner_accepted']))
            rows.append(r)
    counts, contrasts = [], []
    index = {(r['cohort'], r['case_id'], r['profile'], r['method']): r for r in rows}
    for cohort in ['fresh', 'prior_development', 'key']:
        for stratum in ['all', 'dynamic', 'no_target']:
            for method in cfg['evaluation_methods']:
                rs = [r for r in rows if r['cohort'] == cohort and r['method'] == method and
                    (stratum == 'all' or r['target_present'] == (stratum == 'dynamic'))]
                if not rs:
                    continue
                counts.append(dict(cohort=cohort, stratum=stratum, method=method,
                    episodes=len(rs), maps=len({r['map_group'] for r in rs}),
                    success=sum(r['success'] for r in rs), contact=sum(r['geometric_contact'] for r in rs),
                    static_contact=sum(r['static_contact'] for r in rs), dynamic_contact=sum(r['dynamic_contact'] for r in rs),
                    timeout=sum(r['timeout'] for r in rs),
                    flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in rs),
                    no_backup_steps=sum(r['no_valid_backup_steps'] for r in rs),
                    guard_changes=sum(r['guard_changes'] for r in rs),
                    guard_scheduled=sum(r['guard_scheduled'] for r in rs),
                    accepted_reference_energy_mean=float(np.mean([r['accepted_reference_intervention_energy'] for r in rs]))))
                if method == 'base_sac':
                    continue
                pairs = [(index[cohort, r['case_id'], r['profile'], 'base_sac'], r) for r in rs]
                common = [(a, b) for a, b in pairs if a['success'] and b['success']]
                c = dict(cohort=cohort, stratum=stratum, success=bootstrap(pairs, 'success'),
                    contact=bootstrap(pairs, 'geometric_contact'),
                    success_gained=sum(b['success'] and not a['success'] for a, b in pairs),
                    success_lost=sum(a['success'] and not b['success'] for a, b in pairs),
                    contacts_added=sum(b['geometric_contact'] and not a['geometric_contact'] for a, b in pairs),
                    contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a, b in pairs),
                    common_success_episodes=len(common))
                for label, key in [('travel_time', 'sim_s'), ('tv_per_distance', 'tv_per_distance')]:
                    av = np.mean([a[key] for a, b in common]) if common else None
                    bv = np.mean([b[key] for a, b in common]) if common else None
                    c[label+'_change_pct_common_success'] = 100*(bv/av-1) if av else None
                contrasts.append(c)
    csv_write(out/'counts.csv', counts)
    csv_write(out/'guard_events.csv', guard_rows)
    csv_write(out/'episode_timing.csv', timing)
    csv_write(out/'trajectory_clearance.csv', [{k: r[k] for k in ['case_id', 'cohort', 'profile', 'method',
        'whole_static_sampled_lower_m', 'whole_static_continuous_lower_m', 'whole_dynamic_sampled_gap_m',
        'whole_dynamic_continuous_lower_m', 'clearance_sample_interval_s']} for r in rows])
    save(out/'contrasts.json', contrasts)
    save(out/'changed_episodes.json', changes)
    save(out/'contact_events.json', events)
    save(out/'rows.json', rows)
    save(out/'trace_manifest.json', trace_manifest)
    result = dict(state='completed', paired_records=len(rows), newly_evaluated_episodes=len(new_rows),
        inherited_baseline_episodes=len(old_rows), new_physical_intervals=done['physical_intervals'],
        unchanged_physical_parity_episodes=sum(not r['guard_changes'] for r in new_rows),
        source_sha256=sha(__file__), persistent_certificate_coverage=0, independent_test_used=False)
    save(out/'completed.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
