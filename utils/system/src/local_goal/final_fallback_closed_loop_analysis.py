"""Matched full-start outcomes with explicit reuse and finite-check semantics."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .remainder_release_analysis import interval
from .route_option_analysis import raw_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    completed = read(root/'evaluation_v1/completed.json')
    assert completed['state'] == 'completed'
    declaration = read(root/'evaluation_v1/declaration.json')
    assert all(sha(p) == h for p, h in declaration['source_sha256'].items())
    cfg = read(read(declaration['config'])['base_config'])
    rows = [read(p) for p in sorted((root/'evaluation_v1').glob('*/*/rows/*.json'))]
    assert len(rows) == completed['episodes']
    signatures, contacts, timing = {}, [], []
    for row in rows:
        records = raw_trace(row)
        signatures[row['method'], row['case_id'], row['profile']] = np.array([
            r['state']+r['state_after']+r['physical_input'] for r in records])
        row['full_window_missing_steps'] = sum(not r['timing']['selected_finite'] for r in records)
        row['full_and_remaining_missing_steps'] = sum(not r['timing']['selected_finite'] and
            not r['timing']['remaining_window_valid'] for r in records)
        row['physical_waiting_s'] = cfg['dt']*sum(r['state_after'][3] < .1 for r in records)
        row['synchronous_chain_wall_ms'] = [r['timing']['measured_complete_chain_wall_ms'] for r in records]
        if row['geometric_contact']:
            last, prior = records[-1], records[-2]['timing'] if len(records) > 1 else {}
            applied = last['timing']['application_state_error'] <= cfg['stage3e_state_tolerance']
            contacts.append(dict(method=row['method'], case_id=row['case_id'], profile=row['profile'],
                time_s=last['t'], speed=last['state'][3], actual_input=last['physical_input'],
                prior_scheduled_full_check=bool(applied and prior.get('selected_finite', False)),
                prior_scheduled_remaining_check=bool(applied and prior.get('remaining_window_valid', False)),
                carried_after_application_rejection=not applied, trace=row['trace']))
    baseline = {(r['case_id'], r['profile']): r for r in rows if r['method'] == 'passive_baseline'}
    decision_links = []
    lawful_events = {}
    strata = {}
    for row in rows:
        if row['method'] == 'passive_baseline':
            continue
        base = baseline[row['case_id'], row['profile']]
        event = row['release_choice']
        if event is not None:
            event_key = row['case_id'], row['profile']
            signature = (event['tick'], event['x'], event['descriptors'], event['original_end_tick'])
            if event_key in lawful_events:
                assert lawful_events[event_key] == signature
            else:
                lawful_events[event_key] = signature
        detected = bool(event['detected_ever']) if event else None
        key = row['method'], detected
        aggregate = strata.setdefault(key, dict(method=row['method'],
            detected_at_choice=detected, episodes=0, nonzero_choices=0, remaining_scheduled_episodes=0,
            success_gained=0, success_lost=0, contacts_added=0, contacts_removed=0))
        link = dict(method=row['method'], case_id=row['case_id'], profile=row['profile'],
            detected_at_choice=detected, choice=event['choice'] if event else None,
            choice_tick=event['tick'] if event else None, remaining_scheduled=row['remaining_scheduled'],
            success_gained=not base['success'] and row['success'],
            success_lost=base['success'] and not row['success'],
            contacts_added=not base['geometric_contact'] and row['geometric_contact'],
            contacts_removed=base['geometric_contact'] and not row['geometric_contact'])
        decision_links.append(link)
        aggregate['episodes'] += 1
        aggregate['nonzero_choices'] += int(event is not None and event['choice'] > 0)
        aggregate['remaining_scheduled_episodes'] += int(row['remaining_scheduled'] > 0)
        for name in ['success_gained', 'success_lost', 'contacts_added', 'contacts_removed']:
            aggregate[name] += int(link[name])
    csv_write(out/'decision_outcome_links.csv', decision_links)
    csv_write(out/'choice_strata.csv', list(strata.values()))
    counts, contrasts, cohort = [], [], []
    for method in sorted({r['method'] for r in rows}):
        selected = [r for r in rows if r['method'] == method]
        counts.append(dict(method=method, episodes=len(selected), maps=len({r['map_group'] for r in selected}),
            success=sum(r['success'] for r in selected), contact=sum(r['geometric_contact'] for r in selected),
            timeout=sum(r['timeout'] for r in selected),
            flag_only=sum(r['collision'] and not r['geometric_contact'] for r in selected),
            new_full_start_episodes=sum(r['new_full_start_episode'] for r in selected),
            scheduled_remaining=sum(r['remaining_scheduled'] for r in selected),
            mean_waiting_s=float(np.mean([r['physical_waiting_s'] for r in selected])),
            full_window_missing_steps=sum(r['full_window_missing_steps'] for r in selected),
            full_and_remaining_missing_steps=sum(r['full_and_remaining_missing_steps'] for r in selected),
            mean_accepted_reference_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in selected])),
            physical_intervals=sum(r['steps'] for r in selected)))
        chain = np.array([value for r in selected for value in r['synchronous_chain_wall_ms']])
        value_ms = [v for r in selected for v in r.get('value_selection_wall_ms', [])]
        timing.append(dict(method=method, synchronous_chain_p95_ms=float(np.percentile(chain, 95)),
            synchronous_chain_p99_ms=float(np.percentile(chain, 99)),
            value_selection_calls=len(value_ms), value_selection_p95_ms=float(np.percentile(value_ms, 95)) if value_ms else None,
            baseline_runtime_from_previous_execution=method == 'passive_baseline',
            real_wall_clock_servo_revalidated=False, matched_runtime_load=False))
        for present in [False, True]:
            subset = [r for r in selected if r['target_present'] == present]
            cohort.append(dict(method=method, target_present_evaluator_only=present, episodes=len(subset),
                maps=len({r['map_group'] for r in subset}), success=sum(r['success'] for r in subset),
                contact=sum(r['geometric_contact'] for r in subset), timeout=sum(r['timeout'] for r in subset)))
        if method == 'passive_baseline':
            continue
        pairs = [(baseline[r['case_id'], r['profile']], r) for r in selected]
        parity = 0
        for a, b in pairs:
            assert all(a[k] == b[k] for k in ['seed', 'dynamic_seed', 'geometry_sha256', 'latency_sha256', 'checkpoint_sha256'])
            if b['remaining_scheduled'] == 0:
                left = signatures['passive_baseline', b['case_id'], b['profile']]
                right = signatures[method, b['case_id'], b['profile']]
                assert left.shape == right.shape and np.array_equal(left, right)
                parity += 1
        delta = [int(b['success'])-int(a['success']) for a, b in pairs]
        common = [(a, b) for a, b in pairs if a['success'] and b['success']]
        contrasts.append(dict(method=method, success_difference=float(np.mean(delta)),
            map_cluster_bootstrap95=interval(delta, [b['map_group'] for a, b in pairs]),
            success_gained=sum(not a['success'] and b['success'] for a, b in pairs),
            success_lost=sum(a['success'] and not b['success'] for a, b in pairs),
            contacts_added=sum(not a['geometric_contact'] and b['geometric_contact'] for a, b in pairs),
            contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a, b in pairs),
            no_remaining_schedule_physical_parity_episodes=parity, common_success=len(common),
            common_success_travel_time_change=float(np.mean([b['steps'] for a, b in common])/
                np.mean([a['steps'] for a, b in common])-1) if common else None,
            common_success_tv_per_distance_change=float(np.mean([b['tv']/max(b['travelled_m'], 1e-9) for a, b in common])/
                np.mean([a['tv']/max(a['travelled_m'], 1e-9) for a, b in common])-1) if common else None))
    csv_write(out/'counts.csv', counts)
    csv_write(out/'target_cohorts.csv', cohort)
    save(out/'contrasts.json', contrasts)
    save(out/'contact_events.json', contacts)
    save(out/'runtime.json', timing)
    save(out/'trace_manifest.json', {r['trace']: sha(r['trace']) for r in rows})
    from .common import setup
    setup(True)
    import torch
    from .remainder_release_value import ArraySelector
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    selector = ArraySelector(read(root/'fit_v1/completed.json')['checkpoint'])
    key_choices = []
    for case in ['mfuture_23002001_1', 'mfuture_23002002_0']:
        group = read(root/'pilot_v2'/case/'trace_frozen/group.json')
        choice = selector(np.asarray(group['x'], np.float32), np.asarray(group['descriptors'], np.float32))
        key_choices.append(dict(case_id=case, choice=choice, outcome=group['outcomes'][choice],
            evaluated_from_actual_saved_continuation=True, new_physical_intervals=0,
            diagnostic_case_not_independent_test=True))
    save(out/'diagnostic_pilot_model_choices.json', key_choices)
    learned = next(r for r in counts if r['method'] == 'learned_release')
    save(out/'completed.json', dict(state='completed', counts=counts, contrasts=contrasts,
        matched_lawful_choice_groups=len(lawful_events), lawful_choice_features_match=True,
        learned_success_difference_vs_highest_success_baseline=learned['success']-
            max(r['success'] for r in counts if r['method'] != 'learned_release'),
        contacts_with_prior_full_or_remaining_check=sum(r['prior_scheduled_full_check'] or
            r['prior_scheduled_remaining_check'] for r in contacts),
        new_full_start_episodes=completed['new_full_start_episodes'],
        new_physical_intervals=completed['new_physical_intervals'],
        reused_reference_episodes=completed['reused_reference_episodes'],
        additional_gpu_optimizer_updates=0, actor_updates=0,
        independent_test=False, persistent_certificate_coverage=0, scientific_goal_achieved=False))
    print(read(out/'completed.json'), flush=True)


if __name__ == '__main__':
    main()
