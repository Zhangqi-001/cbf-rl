"""Read saved raw traces, including first physical divergence and collisions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .joint_recourse_benchmark import summarize
from .adaptive_entry_analysis import percentile
from .anchored_closed_loop import contrasts
from .anchored_closed_loop_analysis import raw
from .queue_application_check import verify_application


def load_rows(root):
    return [read(p) for p in sorted(Path(root).glob('*/*/rows/*.json'))]


def physical(records):
    return np.asarray([np.r_[r['state'], r['state_after'], r['physical_input']] for r in records])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.root)
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    assert not any(output.iterdir()), 'Analysis output must be empty before writing'
    rows = load_rows(root/'development')
    assert len(rows) == cfg['expected_episodes']
    assert read(root/'development/declaration.json')['config_sha256'] == sha(args.config)
    assert len({(r['method'], r['case_id'], r['profile']) for r in rows}) == len(rows)
    result = summarize(rows, cfg)
    matrices, dispatch, decisions = {}, {}, {}
    times, counters = defaultdict(list), defaultdict(Counter)
    events, contacts, episodes = [], [], []
    for number, row in enumerate(rows, 1):
        records = raw(row)
        check = verify_application(records, read(cfg['base_config']))
        assert check['maximum_accepted_application_error'] == 0.
        method = row['method']
        key = row['case_id'], row['profile'], method
        matrices[key] = physical(records)
        dispatch[key] = np.asarray([r['timing']['scheduled_action'] for r in records])
        decisions[key] = [(r['timing']['adaptive_entry'], r['timing'].get('adaptive_handoff', {})) for r in records]
        finite = 0
        for i, r in enumerate(records):
            t = r['timing']
            entry, active = decisions[key][i]
            finite += bool(t['selected_finite'] or t['remaining_window_valid'] or active.get('used'))
            for name, source in [('complete_sync', 'measured_complete_chain_wall_ms'),
                ('controller', 'measured_controller_wall_ms'), ('observation', 'measured_observation_ms')]:
                times[method, name].append(t[source])
            times[method, 'entry_hook'].append(entry['hook_ms'])
            if entry['searched']:
                times[method, 'initial_candidate_build'].append(entry['candidate_build_ms'])
                counters[method]['entry_searches'] += 1
                counters[method]['entry_empty'] += entry['lawful_first_families'] == 0
                counters[method]['entry_original_valid'] += bool(entry.get('original_candidate_valid'))
                counters[method]['entry_original_chosen'] += entry.get('selected_kind') == 'original'
                counters[method]['entry_new_chosen'] += entry['selected']
            if active.get('requested'):
                times[method, 'active_hook'].append(active['hook_ms'])
                counters[method]['active_boundaries'] += 1
                counters[method]['ready_boundaries'] += i >= active['min_until_tick']
                counters[method]['new_handoff_plans'] += bool(active.get('new_plan'))
                counters[method]['original_handoffs'] += bool(active.get('original_release'))
                counters[method]['invalid_remainders'] += not active.get('old_plan_check', {}).get('valid', False)
            if active.get('candidate_build_ms', 0.) > 0:
                times[method, 'handoff_candidate_build'].append(active['candidate_build_ms'])
                counters[method]['handoff_searches'] += 1
            for phase, info in [('entry', entry), ('handoff', active)]:
                if not (phase == 'entry' and info['searched'] or phase == 'handoff' and
                        (info.get('candidate_build_ms', 0.) > 0 or info.get('original_release'))):
                    continue
                kinds, values = info.get('candidate_kind', []), info.get('candidate_task_scores', [])
                score = {kind:min(v for k, v in zip(kinds, values) if k == kind) for kind in set(kinds)}
                events.append(dict(case_id=row['case_id'], profile=row['profile'], method=method,
                    map_group=row['map_group'], target_present=row['target_present'], tick=i, t=r['t'],
                    phase=phase, selected_kind=info.get('selected_kind', 'new' if info.get('selected') else
                        'original' if info.get('original_release') else None),
                    selected_first=info.get('selected_first'), selected_suffix=info.get('selected_suffix'),
                    original_task_score=score.get('original', info.get('original_task_score')),
                    retained_task_score=score.get('retained', info.get('retained_task_score')),
                    best_new_task_score=score.get('new'), comparison_horizon=info.get('comparison_horizon'),
                    original_candidate_valid=info.get('original_candidate_valid', 'original' in kinds),
                    new_plan=info.get('new_plan', False), original_release=info.get('original_release', False),
                    state=r['state'], current_input=r['physical_input'], scheduled_input=t['scheduled_action'],
                    lawful_detected=row['first_lawful_detection_tick'] is not None and i >= row['first_lawful_detection_tick'],
                    success=row['success'], contact=row['geometric_contact'], timeout=row['timeout'], trace=row['trace']))
        episodes.append(dict(case_id=row['case_id'], profile=row['profile'], method=method,
            checked_finite_dispatches=finite, no_checked_finite_dispatches=len(records)-finite,
            near_rest_s=sum(r['state_after'][3] < .02 for r in records)*.1,
            first_near_rest_boundary_s=next(((i+1)*.1 for i,r in enumerate(records) if r['state_after'][3] < .02), None),
            final_goal_distance=row['final_goal_distance'], first_lawful_detection_tick=row['first_lawful_detection_tick']))
        if row['collision']:
            last = records[-1]
            used = [i for i,r in enumerate(records) if r['timing'].get('adaptive_handoff', {}).get('used')]
            contacts.append(dict(case_id=row['case_id'], profile=row['profile'], method=method,
                collision_class=row['collision_class'], geometric_contact=row['geometric_contact'],
                first_dynamic_contact_s=row['first_dynamic_contact_s'],
                terminal_interval_start_s=last['t'], terminal_state=last['state'],
                terminal_state_after=last['state_after'], terminal_input=last['physical_input'],
                terminal_scope=last['timing']['continuation_scope'],
                last_new_dispatch_tick=used[-1] if used else None,
                terminal_target_before=last['actuation_segments'][0]['target_before_evaluator'],
                terminal_target_after=last['actuation_segments'][-1]['target_evaluator'],
                first_lawful_detection_tick=row['first_lawful_detection_tick'],
                first_exact_rest_boundary_s=next(((j+1)*.1 for j,r in enumerate(records) if r['state_after'][3] == 0.), None),
                entry_search_ticks=[j for j,r in enumerate(records) if r['timing']['adaptive_entry']['searched']],
                entry_legal_family_counts=[r['timing']['adaptive_entry']['lawful_first_families']
                    for r in records if r['timing']['adaptive_entry']['searched']],
                terminal_entry=last['timing']['adaptive_entry'],
                terminal_handoff=last['timing'].get('adaptive_handoff'), trace=row['trace']))
        del records
        if number % 80 == 0:
            print(dict(analyzed=number, expected=len(rows)), flush=True)
    pairs = []
    lookup = {(r['case_id'], r['profile'], r['method']): r for r in rows}
    for a in rows:
        if a['method'] != cfg['primary']:
            continue
        key = a['case_id'], a['profile']
        for comparator in cfg['comparators']:
            b = lookup[*key, comparator]
            pa, pb = matrices[*key, cfg['primary']], matrices[*key, comparator]
            n = min(len(pa), len(pb))
            error = np.max(abs(pa[:n]-pb[:n]), axis=1)
            changed = np.flatnonzero(error > 0.)
            da, db = dispatch[*key, cfg['primary']], dispatch[*key, comparator]
            command_difference = np.max(abs(da[:n]-db[:n]), axis=1)
            different_dispatch = np.flatnonzero(command_difference > 0.)
            significant_dispatch = np.flatnonzero(command_difference > 1e-8)
            first = int(different_dispatch[0]) if len(different_dispatch) else None
            if first is not None:
                # A choice affects only the following interval; its own
                # physical interval remains the shared committed input.
                assert np.max(abs(pa[:first+1]-pb[:first+1])) == 0.
            pairs.append(dict(case_id=key[0], profile=key[1], map_group=a['map_group'],
                target_present=a['target_present'], method=cfg['primary'], comparator=comparator,
                success_gained=a['success'] and not b['success'], success_lost=b['success'] and not a['success'],
                contact_added=a['geometric_contact'] and not b['geometric_contact'],
                contact_removed=b['geometric_contact'] and not a['geometric_contact'],
                common_intervals=n, maximum_physical_error=float(error.max()),
                first_physical_difference_tick=int(changed[0]) if len(changed) else None,
                first_dispatch_difference_tick=first,
                first_dispatch_difference_over_1e8_tick=int(significant_dispatch[0]) if len(significant_dispatch) else None,
                primary_first_choice=None if first is None else decisions[*key, cfg['primary']][first],
                comparator_first_choice=None if first is None else decisions[*key, comparator][first],
                primary_trace=a['trace'], baseline_trace=b['trace']))
    breakdown = []
    for field in ['target_present', 'family', 'profile']:
        for value in sorted({r[field] for r in rows}, key=str):
            for method in cfg['methods']:
                rr = [r for r in rows if r['method'] == method and r[field] == value]
                breakdown.append(dict(field=field, value=value, method=method, episodes=len(rr),
                    success=sum(r['success'] for r in rr), contact=sum(r['geometric_contact'] for r in rr),
                    timeout=sum(r['timeout'] for r in rr)))
    metrics = []
    for method in cfg['methods']:
        rr = [r for r in rows if r['method'] == method]
        success = [r for r in rr if r['success']]
        details = [r for r in episodes if r['method'] == method]
        metrics.append(dict(method=method, mean_waiting_s=float(np.mean([r['waiting_s'] for r in rr])),
            mean_success_time_s=float(np.mean([r['sim_s'] for r in success])) if success else None,
            mean_tv_per_m=float(np.mean([r['tv_per_m'] for r in rr])),
            mean_intervention_energy=float(np.mean([r['intervention_energy'] for r in rr])),
            mean_accepted_reference_intervention_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in rr])),
            mean_no_valid_backup_steps=float(np.mean([r['no_valid_backup_steps'] for r in rr])),
            checked_finite_dispatches=sum(r['checked_finite_dispatches'] for r in details),
            no_checked_finite_dispatches=sum(r['no_checked_finite_dispatches'] for r in details),
            minimum_dynamic_gap=min((r['dense_min_dynamic_gap'] for r in rr if r['dense_min_dynamic_gap'] is not None), default=None),
            physical_rate_violations=sum(r['physical_rate_violations'] for r in rr),
            common_clock_deadline_misses=sum(r['executor_deadline_misses'] for r in rr)))
    # Verify unchanged forced and original implementations against the frozen
    # prior run on the seen integration case, without adding reused intervals.
    parity, integration_events = [], []
    for row in load_rows(root/'integration'):
        for record in raw(row):
            e, h = record['timing']['adaptive_entry'], record['timing'].get('adaptive_handoff', {})
            if e.get('selected') or h.get('new_plan') or h.get('original_release'):
                integration_events.append(dict(method=row['method'], profile=row['profile'],
                    case_id=row['case_id'], tick=e['tick'], t=record['t'], entry=e, handoff=h,
                    state=record['state'], scheduled_input=record['timing']['scheduled_action']))
        if row['method'] not in ['detected_rule', 'forced_entry']:
            continue
        old_method = 'adaptive_replan' if row['method'] == 'forced_entry' else 'detected_rule'
        prior_path = Path('results/local_adaptive_handoff_20261109/full_start_integration_v1')/old_method/row['profile']/'rows'/Path(row['source_row']).name
        if not prior_path.exists():
            prior_path = Path('results/local_adaptive_handoff_20261109/full_start_remainder_v1')/old_method/row['profile']/'rows'/Path(row['source_row']).name
        old = read(prior_path)
        p, q = physical(raw(row)), physical(raw(old))
        assert p.shape == q.shape and np.array_equal(p, q)
        parity.append(dict(method=row['method'], profile=row['profile'], source=str(prior_path), physical_error=0.))
    pooled = [dict(method=m, component=name, **percentile(values)) for (m, name), values in sorted(times.items())]
    result.update(config_sha256=sha(args.config), maps=cfg['maps'], distinct_instances=len(cfg['cases']),
        extra_contrasts=[contrasts(rows, m, 'detected_rule') for m in ['forced_entry', 'guarded_entry']],
        pooled_runtime=pooled, mechanism_counters=dict(counters), metrics=metrics, breakdown=breakdown,
        integration=read(root/'integration/completed.json'), frozen_implementation_parity=parity,
        collision_flag_events=len(contacts), geometric_contacts=sum(x['geometric_contact'] for x in rows),
        all_new_physical_intervals=result['actual_physical_intervals']+read(root/'integration/completed.json')['actual_physical_intervals'],
        source_sha256={__file__:sha(__file__)})
    for name, values in [('summary', rows), ('paired_outcomes', pairs), ('method_counts', result['methods']),
        ('method_metrics', metrics), ('breakdown', breakdown), ('episode_details', episodes),
        ('choice_events', events), ('runtime_pooled', pooled), ('frozen_parity', parity)]:
        csv_write(output/f'{name}.csv', values)
    save(output/'paired_outcomes.json', pairs)
    save(output/'collision_events.json', contacts)
    save(output/'integration_choice_events.json', integration_events)
    save(output/'completed.json', result)
    print(dict(state='completed', episodes=len(rows), physical_intervals=result['all_new_physical_intervals'],
        methods=result['methods'], gate=result['development_actor_gate_passed']), flush=True)


if __name__ == '__main__':
    main()
