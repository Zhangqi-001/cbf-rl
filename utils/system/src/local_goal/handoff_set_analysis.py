"""Map-paired closed-loop analysis of the single shared-baseline change."""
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
    finished = read(root/'evaluation_v1/completed.json')
    assert finished['state'] == 'completed'
    out.mkdir(parents=True, exist_ok=False)
    rows = [read(p) for p in (root/'evaluation_v1').glob('*/*/*/rows/*.json')]
    assert len(rows) == finished['episodes'] == 384
    assert sum(r['steps'] for r in rows) == finished['physical_intervals']
    index = {(r['cohort'], r['case_id'], r['profile'], r['method']): r for r in rows}
    contacts, decisions, parity, clearance, timing = [], [], [], [], []
    for r in rows:
        baseline = index[r['cohort'], r['case_id'], r['profile'], 'base_sac']
        assert all(r[k] == baseline[k] for k in ['seed', 'dynamic_seed', 'geometry_sha256',
            'checkpoint_sha256', 'latency_sha256'])
        assert sha(r['trace']) == r['trace_sha256']
        assert r['physical_rate_violations'] == r['truth_exclusions'] == 0
        assert r['application_check']['maximum_accepted_application_error'] < 1e-7
        records = raw_trace(r)
        gaps = trajectory_clearance(r, base_cfg, records)
        clearance.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'], **gaps))
        r.update(gaps)
        durations = [v['timing']['measured_complete_chain_wall_ms'] for v in records]
        timing.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'],
            samples=len(durations), p95_ms=float(np.percentile(durations, 95)),
            p99_ms=float(np.percentile(durations, 99)), over100_fraction=float(np.mean(np.asarray(durations) > 100))))
        for v in records:
            choice = v['timing']['intervention_choice']
            if choice is not None and (choice['scores'] is not None or choice['reason'] == 'undefined_route_features'):
                decisions.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'],
                    tick=choice['tick'], candidate=choice['candidate'], reason=choice['reason'],
                    maximum_score=None if choice['scores'] is None else max(choice['scores']),
                    minimum_added_contact=None if choice['scores'] is None else min(choice['predicted_added_contact'])))
        if r['geometric_contact']:
            last = records[-1]
            previous_finite = previous_forced = False
            for before, after in zip(records, records[1:]):
                if after['timing']['application_state_error'] <= base_cfg['stage3e_state_tolerance']:
                    previous_finite = before['timing']['selected_finite']
                    previous_forced = before['timing']['task_prefix']['used']
            # A complete subinterval is stationary when v=0 and its executed
            # acceleration is nonpositive under the unchanged v>=0 dynamics.
            rest_before = 0
            last_rest = all(abs(s['state'][3]) < 1e-8 and s['action'][0] <= 0 for s in last['actuation_segments'])
            for before in (reversed(records[:-1]) if last_rest else []):
                segments = before['actuation_segments']
                if not all(abs(s['state'][3]) < 1e-8 and s['action'][0] <= 0 for s in segments):
                    break
                rest_before += 1
            event = dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'],
                interval_start_s=last['t'], speed_before=last['state'][3], speed_after=last['state_after'][3],
                input=last['physical_input'], actual_input_previous_boundary_finite=previous_finite,
                actual_input_from_intervention=previous_forced, trace=r['trace'],
                first_detected_record_s=next((v['t'] for v in records if v['detected_ever']), None),
                first_no_full_window_s=next((v['t'] for v in records if not v['timing']['selected_finite']), None),
                contact_interval_strict_stationary=last_rest,
                strict_stationary_duration_before_contact_interval_lower_s=rest_before*base_cfg['dt'])
            if rest_before and r['target_present']:
                from src.stage2b.motion import rectangle_circle_gaps
                first = records[-rest_before-1]['actuation_segments'][0]
                end = last['actuation_segments'][-1]
                poses = np.asarray([first['state'], last['state_after']])
                targets = np.asarray([first['target_before_evaluator'], end['target_evaluator']])
                gaps = rectangle_circle_gaps(poses, targets, base_cfg['target_radius'],
                    base_cfg['vehicle_length'], base_cfg['vehicle_width'])
                event.update(dynamic_gap_at_stationary_start_m=float(gaps[0]),
                    dynamic_gap_after_contact_interval_m=float(gaps[1]),
                    target_positions_evaluator_only=targets.tolist())
            contacts.append(event)
        if r['cohort'] != 'fresh' and r['method'] == 'base_sac':
            cohort = 'fresh' if r['cohort'] == 'prior_development' else 'key'
            old = Path('results/local_option_handoff_20261108/evaluation_v1')/cohort/'base_sac'/r['profile']/'rows'/Path(r['source_row']).name
            previous = read(old)
            error = physical_error(records, raw_trace(previous))
            assert error == 0
            parity.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], physical_error=error))
        if r['method'] != 'base_sac':
            error = physical_error(records, raw_trace(baseline)) if r['interventions_selected'] == 0 else None
            if error is not None:
                assert error == 0
            r['physical_error_vs_base_when_no_intervention'] = error
    counts, contrasts = [], []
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
                    timeout=sum(r['timeout'] for r in rs),
                    flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in rs),
                    interventions=sum(r['interventions_selected'] for r in rs),
                    retained=sum('/retain' in (r['selected_mode'] or '') for r in rs),
                    no_backup_steps=sum(r['no_valid_backup_steps'] for r in rs),
                    control_intervals=sum(r['steps'] for r in rs),
                    mean_static_continuous_lower_m=float(np.mean([r['whole_static_continuous_lower_m'] for r in rs])),
                    mean_dynamic_sampled_gap_m=float(np.mean([r['whole_dynamic_sampled_gap_m'] for r in rs
                        if r['target_present']])) if any(r['target_present'] for r in rs) else None))
                if method == 'base_sac':
                    continue
                pairs = [(index[cohort, r['case_id'], r['profile'], 'base_sac'], r) for r in rs]
                common = [(a, b) for a, b in pairs if a['success'] and b['success']]
                comparison = dict(cohort=cohort, stratum=stratum, method=method,
                    success=bootstrap(pairs, 'success'), contact=bootstrap(pairs, 'geometric_contact'),
                    success_gained=sum(b['success'] and not a['success'] for a, b in pairs),
                    success_lost=sum(a['success'] and not b['success'] for a, b in pairs),
                    contacts_added=sum(b['geometric_contact'] and not a['geometric_contact'] for a, b in pairs),
                    contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a, b in pairs),
                    common_success_episodes=len(common))
                for label, key in [('travel_time', 'sim_s'), ('tv_per_distance', 'tv_per_distance')]:
                    av = np.mean([a[key] for a, b in common]) if common else None
                    bv = np.mean([b[key] for a, b in common]) if common else None
                    comparison[label+'_change_pct_common_success'] = 100*(bv/av-1) if av else None
                contrasts.append(comparison)
    assert len(parity) == 48
    csv_write(out/'counts.csv', counts)
    csv_write(out/'decisions.csv', decisions)
    csv_write(out/'trajectory_clearance.csv', clearance)
    csv_write(out/'episode_synchronous_timing.csv', timing)
    csv_write(out/'historical_baseline_physical_parity.csv', parity)
    save(out/'contrasts.json', contrasts)
    save(out/'contact_events.json', contacts)
    save(out/'rows.json', rows)
    result = dict(state='completed', episodes=len(rows), physical_intervals=finished['physical_intervals'],
        no_intervention_physical_parity_episodes=sum(r.get('physical_error_vs_base_when_no_intervention') == 0 for r in rows),
        historical_baseline_physical_parity_episodes=len(parity), independent_test_used=False,
        contacts=len(contacts), zero_speed_contact_interval_boundaries=sum(abs(c['speed_before']) < 1e-8 and
            abs(c['speed_after']) < 1e-8 for c in contacts),
        actual_contact_input_previous_finite=sum(c['actual_input_previous_boundary_finite'] for c in contacts),
        actual_contact_input_from_intervention=sum(c['actual_input_from_intervention'] for c in contacts),
        fresh_baseline_contacts=sum(c['cohort'] == 'fresh' and c['method'] == 'base_sac' for c in contacts),
        fresh_baseline_contacts_after_strict_stationary=sum(c['cohort'] == 'fresh' and c['method'] == 'base_sac' and
            c['strict_stationary_duration_before_contact_interval_lower_s'] > 0 for c in contacts),
        source_sha256=sha(__file__), thresholds_changed=False)
    save(out/'completed.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
