"""Count actual futures and value selections without joining them into episodes."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .conditional_fallback_fit import arrays, map_average
from .remainder_release_plots import trace as load_trace


def outcomes_for(g, choice):
    return [f['outcomes'][choice] for f in g['futures']]


def policy(groups, indices, choices, name):
    units = []
    selected_rows = []
    for i, choice in zip(indices, choices):
        g = groups[i]
        outcomes = outcomes_for(g, choice)
        base = outcomes_for(g, 0)
        row = dict(group=i, case_id=g['case_id'], map_group=g['map_group'], profile=g['profile'],
            split=g['data_split'], method=name, choice=int(choice), detected_at_choice=g['detected_at_choice'],
            sampled_futures=len(outcomes), success=float(np.mean([r['success'] for r in outcomes])),
            contact=float(np.mean([r['contact'] for r in outcomes])),
            timeout=float(np.mean([r['timeout'] for r in outcomes])),
            waiting_s=float(np.mean([r['waiting_s'] for r in outcomes])),
            paired_utility=float(np.mean([r['utility']-b['utility'] for r,b in zip(outcomes,base)])),
            success_gained=sum(r['success'] and not b['success'] for r,b in zip(outcomes,base)),
            success_lost=sum(b['success'] and not r['success'] for r,b in zip(outcomes,base)),
            contacts_added=sum(r['contact'] and not b['contact'] for r,b in zip(outcomes,base)),
            contacts_removed=sum(b['contact'] and not r['contact'] for r,b in zip(outcomes,base)))
        selected_rows.append(row)
        units.extend(outcomes)
    delta = np.array([r['paired_utility'] for r in selected_rows])
    map_ids = np.array([groups[i]['map_group'] for i in indices])
    map_means = np.array([delta[map_ids==m].mean() for m in sorted(set(map_ids))])
    rng = np.random.default_rng(194943)
    interval = np.percentile(rng.choice(map_means,(10000,len(map_means)),replace=True).mean(1),[2.5,97.5])
    summary = dict(split=groups[indices[0]]['data_split'], method=name, groups=len(indices),
        maps=len(map_means), conditional_continuations=len(units),
        raw_success=sum(r['success'] for r in units), raw_contact=sum(r['contact'] for r in units),
        raw_timeout=sum(r['timeout'] for r in units),
        group_weighted_success=float(np.mean([r['success'] for r in selected_rows])),
        group_weighted_contact=float(np.mean([r['contact'] for r in selected_rows])),
        mean_map_paired_utility=float(map_means.mean()),
        map_cluster_bootstrap95_low=float(interval[0]), map_cluster_bootstrap95_high=float(interval[1]),
        mean_waiting_s=float(np.mean([r['waiting_s'] for r in selected_rows])),
        **{k:sum(r[k] for r in selected_rows) for k in ['success_gained','success_lost','contacts_added','contacts_removed']},
        choices=np.bincount(choices,minlength=5).tolist(),
        is_complete_start_policy_evaluation=False, selection_is_one_actual_state_per_reference_episode=True)
    return summary, selected_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--fit', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    groups, a = arrays(args.data)
    fit = read(Path(args.fit)/'completed.json')
    assert fit['state'] == 'completed'
    definition = read(read(Path(args.fit)/'declaration.json')['config'])
    physical_config = read(definition['base_config'])
    application_tolerance = physical_config['stage3e_state_tolerance']
    rows, group_rows, distribution_rows = [], [], []
    for i, g in enumerate(groups):
        values = np.asarray([[r['utility'] for r in f['outcomes']] for f in g['futures']])
        gains = values-values[:,:1]
        distribution_rows.append(dict(group=i, case_id=g['case_id'], profile=g['profile'],
            map_group=g['map_group'], split=g['data_split'], future_draws=len(values),
            detected=g['detected_at_choice'],
            gain_actions=int((gains.mean(0)[1:] > .05).sum()),
            harm_actions=int((gains.mean(0)[1:] < -.05).sum()),
            mixed_gain_actions=int(((gains[:,1:].max(0)>.05)&(gains[:,1:].min(0)<-.05)).sum()),
            original_gain_reversals=int(((gains[0,1:]>.05)&(gains[:,1:].min(0)<-.05)).sum()),
            max_expected_gain=float(gains.mean(0).max()),
            max_original_gain=float(gains[0].max()),
            best_mean_choice=int(gains.mean(0).argmax()),
            feature_wall_ms=g['feature_wall_ms']))
        for future_index, f in enumerate(g['futures']):
            base = f['outcomes'][0]
            for choice, r in enumerate(f['outcomes']):
                rows.append(dict(group=i, case_id=g['case_id'], map_group=g['map_group'],
                    profile=g['profile'], split=g['data_split'], future=future_index, choice=choice,
                    success=r['success'], contact=r['contact'], timeout=r['timeout'],
                    steps=r['steps'], waiting_s=r['waiting_s'], utility=r['utility'],
                    delta_utility=r['utility']-base['utility'],
                    scheduled_remaining_steps=r['scheduled_remaining_steps'],
                    trace=r['trace'], trace_sha256=r['trace_sha256'],
                    reused_prior=r.get('reused_prior_continuation',False)))
    csv_write(root/'continuations.csv', rows)
    csv_write(root/'future_variability.csv', distribution_rows)
    contacts = []
    for row in rows:
        if not row['contact']:
            continue
        records = load_trace(row['trace'])
        last = records[-1]
        previous = records[-2]['timing'] if len(records) > 1 else None
        applied = last['timing']['application_state_error'] <= application_tolerance
        stationary = 0
        for r in records[-2::-1]:
            if not all(s['state'][3] <= 1e-10 and s['action'][0] <= 0.
                    for s in r['actuation_segments']):
                break
            if r['state_after'][3] > 1e-10:
                break
            stationary += 1
        contacts.append(dict(group=row['group'], case_id=row['case_id'], map_group=row['map_group'],
            profile=row['profile'], future=row['future'], choice=row['choice'],
            time_s=last['t'], speed_before=last['state'][3], speed_after=last['state_after'][3],
            physical_input=last['physical_input'], preceding_stationary_lower_bound_s=.1*stationary,
            prior_record_available=previous is not None,
            prior_applied_full_check=bool(applied and previous and previous.get('selected_finite',False)),
            prior_applied_remainder_check=bool(applied and previous and previous.get('remaining_window_valid',False)),
            applicable_check_audit_uses_record_application_tolerance=application_tolerance,
            application_state_error=last['timing']['application_state_error'], trace=row['trace']))
    save(root/'contact_events.json', contacts)
    illustration = None
    for i,g in enumerate(groups):
        if g['data_split'] != 'training' or len(g['futures']) < 2:
            continue
        for choice in range(1,5):
            outcomes = outcomes_for(g,choice)
            base_outcomes = outcomes_for(g,0)
            gains = [r['utility']-b['utility'] for r,b in zip(outcomes,base_outcomes)]
            if max(gains) > .05 and min(gains) < -.05:
                illustration = dict(group=i, case_id=g['case_id'], profile=g['profile'], choice=choice,
                    source=g['source'], source_sha256=g['source_sha256'],
                    rule='first sorted training group and first nonzero choice with paired utility gain >.05 and <-.05 across sampled futures; post-outcome illustration only')
                break
        if illustration is not None:
            break
    save(root/'illustration_selection.json', illustration)
    policy_rows, summaries = [], []
    for split in ['training','validation']:
        indices = [i for i,g in enumerate(groups) if g['data_split'] == split]
        choices = {f'fixed_{choice}':[choice]*len(indices) for choice in range(5)}
        choices['detected_release'] = [4 if groups[i]['detected_at_choice'] else 0 for i in indices]
        for variant in fit['variants']:
            report = read(Path(args.fit)/variant/('training.json' if split=='training' else 'validation.json'))
            assert len(report['choices']) == len(indices)
            choices[variant] = report['choices']
        for name, selected in choices.items():
            summary, details = policy(groups, indices, selected, name)
            summaries.append(summary)
            policy_rows.extend(details)
    csv_write(root/'policy_summary.csv', summaries)
    csv_write(root/'policy_state_choices.csv', policy_rows)
    save(root/'policy_summary.json', summaries)
    support = []
    for split in ['training','validation']:
        subset = [r for r in distribution_rows if r['split'] == split]
        selected = [r for r in rows if r['split'] == split]
        support.append(dict(split=split, groups=len(subset), maps=len({r['map_group'] for r in subset}),
            target_conditional_groups=sum(r['future_draws']>1 for r in subset),
            unique_state_action_units=4*len(subset), conditional_action_continuations=len(selected),
            **{k:sum(r[k] for r in subset) for k in ['gain_actions','harm_actions','mixed_gain_actions','original_gain_reversals']},
            groups_with_expected_gain=sum(r['max_expected_gain']>.05 for r in subset),
            true_conditional_future_distribution_or_posterior_coverage=False))
    save(root/'support.json', support)
    gate = {name:result['evaluation_gate_passed'] for name,result in fit['variants'].items()}
    save(root/'evaluation_gate.json', dict(primary='temporal_distribution',
        primary_passed=gate['temporal_distribution'], variants=gate,
        predefined_rule=definition['closed_loop_gate'],
        gate_uses_independent_test=False, actor_training_supported=False,
        note='Mean outcomes across sampled futures of one unchanged hidden snapshot; no full-start closed-loop claim.'))
    save(root/'completed.json', dict(state='completed', support=support,
        policies=summaries, evaluation_gate=gate, new_physical_intervals=0,
        contact_continuations=len(contacts),
        contacts_with_prior_applied_full_or_remainder_check=sum(
            r['prior_applied_full_check'] or r['prior_applied_remainder_check'] for r in contacts),
        contacts_without_prior_record=sum(not r['prior_record_available'] for r in contacts),
        new_gpu_optimizer_updates=0, new_actor_updates=0, independent_test=False,
        scientific_goal_achieved=False))
    print(dict(state='completed', support=support, evaluation_gate=gate), flush=True)


if __name__ == '__main__':
    main()
