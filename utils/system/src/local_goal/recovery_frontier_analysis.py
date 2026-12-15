"""Summarize actual, postselected library branches without selecting a policy."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop_analysis import raw
from .queue_application_check import verify_application


def kind(row):
    if row['success']:
        return 'success'
    if row['contact']:
        return 'contact'
    if row['timeout']:
        return 'timeout'
    return row['collision_class']


def trace_diagnostics(row, start, base):
    records = raw(row)
    application = verify_application(records, base)
    used = [i for i, r in enumerate(records) if r['timing']['recovery_frontier']['used']]
    if used:
        assert used == list(range(used[0], used[-1]+1))
        assert used[0] == 0
    checks = [r['timing']['recovery_frontier'] for r in records if r['timing']['recovery_frontier']['used']]
    assert all(c['valid'] and c['executor_ok'] for c in checks)
    assert all(not r['timing']['selected_finite'] for r in records if r['timing']['recovery_frontier']['used'])
    handoff = None if not used or used[-1]+1 >= len(records) else used[-1]+1
    physical_handoff = None if handoff is None or handoff+1 >= len(records) else handoff+1
    detected = next((start+i+1 for i, r in enumerate(records) if r['detected_ever']), None)
    final = records[-1]
    moving = [i for i, r in enumerate(records) if r['state_after'][3] >= .02]
    stopped = final['state_after'][3] < .02
    rest_index = (moving[-1]+1 if moving else 0) if stopped else None
    terminal_rest_s = 0. if rest_index is None else base['dt']*(len(records)-rest_index)
    after = [] if physical_handoff is None else records[physical_handoff:]
    at_handoff = None if physical_handoff is None else records[physical_handoff]
    terminal_speed = float(final['state_after'][3])
    at_end = next((r for i, r in enumerate(records) if start+i == row['plan_end_tick']), None)
    loss=row['first_lost_check']
    applied=sum(before['timing']['recovery_frontier']['used'] and
        after['timing']['application_state_error']<=base['stage3e_state_tolerance']
        for before,after in zip(records,records[1:]))
    return dict(application_check=application, sampled_used_dispatches=len(used),
        actually_applied_frontier_inputs=applied,
        first_used_dispatch_tick=None if not used else start+used[0],
        last_used_dispatch_tick=None if not used else start+used[-1],
        handoff_dispatch_tick=None if handoff is None else start+handoff,
        first_original_physical_input_tick=None if physical_handoff is None else start+physical_handoff,
        handoff_reason=(('executor_deadline_miss' if not loss['check']['executor_ok'] else loss['check']['reason']) if loss else
            'requested_prefix_finished' if row['mode']=='prefix' else 'absolute_plan_dispatches_finished'),
        lawful_detection_boundary_tick=detected,
        final_speed=terminal_speed, stopped_at_termination=bool(stopped),
        final_continuous_near_rest_s=terminal_rest_s,
        post_handoff_physical_intervals=len(after),
        post_handoff_fresh_full_window_steps=sum(r['timing']['selected_finite'] for r in after),
        post_handoff_valid_original_remainder_steps=sum(r['timing']['remaining_window_valid'] for r in after),
        handoff_state=None if at_handoff is None else at_handoff['state'],
        absolute_expiry_state=None if at_end is None else at_end['state'],
        final_state=final['state_after'],
        first_lost_check=row['first_lost_check'],
        maximum_used_plan_state_error=max((c['state_error'] for c in checks), default=0.),
        maximum_used_committed_input_error=max((c['committed_input_error'] for c in checks), default=0.))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg, root, output = read(args.config), Path(args.root), Path(args.output)
    base = read(cfg['base_config'])
    dt = base['dt']
    output.mkdir(parents=True, exist_ok=False)
    data_roots = [root/'pilot_v1', root/'remainder_v1']
    phases = [read(p/'completed.json') for p in data_roots]
    assert all(r['state']=='completed' and r['maximum_replay_error']==0 for r in phases)
    groups, branches, pairs, cases, references = [], [], [], [], []
    for definition in cfg['jobs']:
        case, profile = definition['case'], definition['profile']
        phase = root/('pilot_v1' if definition['part']=='pilot' else 'remainder_v1')
        folder = phase/case['id']/profile
        receipt = read(folder/'completed.json')
        assert receipt['state']=='completed' and receipt['replay_physical_error']==0
        reference = read(folder/'reference_outcome.json')
        references.append(dict(case_id=case['id'],profile=profile,map_group=case['map_group'],
            role=definition['role'],target_present_offline_only=case['target_present'],
            outcome=kind(reference),**reference))
        case_groups = []
        for tick in definition['probe_ticks']:
            group = read(folder/f'group_{tick}.json')
            assert group['tick']==tick and not group['online_hidden_truth_used']
            assert group['eligible_first_families']==len(group['outcomes'])//2
            assert len(group['candidate_library'])==14
            for item in group['candidate_library']:
                assert (item['full_plan'] is not None)==(item['finite_suffixes']>0)
            common = dict(case_id=case['id'],profile=profile,map_group=case['map_group'],
                role=definition['role'],target_present_offline_only=case['target_present'],
                tick=tick,t=tick*dt,lawful_detected=group['lawful_detected_ever'],
                speed=group['state'][3],reference_outcome=kind(reference))
            count = Counter((r['mode'],kind(r)) for r in group['outcomes'])
            summary = dict(common,eligible_first_families=group['eligible_first_families'],
                finite_suffix_pairs=sum(r['finite_suffixes'] for r in group['candidate_library']),
                actual_branches=len(group['outcomes']),
                empty_library=not group['eligible_first_families'],
                **{f'{mode}_{outcome}':count[mode,outcome] for mode in cfg['modes']
                   for outcome in ['success','contact','timeout','conservative_flag_only','unresolved_flag']})
            groups.append(summary)
            case_groups.append(summary)
            indexed = {}
            for row in group['outcomes']:
                diagnostics = trace_diagnostics(row,tick,base)
                assert diagnostics['sampled_used_dispatches']==row['frontier_used_steps']
                assert diagnostics['application_check']['applied_or_legitimately_rejected']
                branch = dict(common,first=row['first'],name=row['name'],suffix=row['suffix'],
                    mode=row['mode'],outcome=kind(row),success=row['success'],contact=row['contact'],
                    timeout=row['timeout'],collision_flag=row['collision_flag'],steps=row['steps'],
                    utility=row['utility'],delta_utility=row['delta_utility'],
                    waiting_s=row['waiting_s'],final_goal_distance=row['final_goal_distance'],
                    plan_end_tick=row['plan_end_tick'],frontier_used_steps=row['frontier_used_steps'],
                    full_original_horizon_checked_steps=row['full_original_horizon_checked_steps'],
                    trace=row['trace'],trace_sha256=row['trace_sha256'],**diagnostics)
                branches.append(branch)
                indexed[row['first'],row['mode']]=branch
            for first in sorted({r['first'] for r in group['outcomes']}):
                prefix,retain=indexed[first,'prefix'],indexed[first,'retain']
                assert prefix['suffix']==retain['suffix']
                pairs.append(dict(common,first=first,name=prefix['name'],suffix=prefix['suffix'],
                    prefix_outcome=prefix['outcome'],retain_outcome=retain['outcome'],
                    prefix_success=prefix['success'],retain_success=retain['success'],
                    prefix_contact=prefix['contact'],retain_contact=retain['contact'],
                    retain_success_gained=retain['success'] and not prefix['success'],
                    retain_success_lost=prefix['success'] and not retain['success'],
                    retain_contact_added=retain['contact'] and not prefix['contact'],
                    retain_contact_removed=prefix['contact'] and not retain['contact'],
                    retain_minus_prefix_utility=retain['utility']-prefix['utility'],
                    prefix_trace=prefix['trace'],retain_trace=retain['trace']))
        latest = lambda key:max((g['tick'] for g in case_groups if key(g)), default=None)
        earliest = lambda key:min((g['tick'] for g in case_groups if key(g)), default=None)
        cases.append(dict(case_id=case['id'],profile=profile,map_group=case['map_group'],
            role=definition['role'],reference_outcome=kind(reference),
            probe_states=len(case_groups),actual_branches=sum(g['actual_branches'] for g in case_groups),
            empty_probe_states=sum(g['empty_library'] for g in case_groups),
            latest_sampled_nonempty_tick=latest(lambda g:not g['empty_library']),
            latest_sampled_success_tick=latest(lambda g:g['prefix_success']+g['retain_success']>0),
            first_sampled_empty_tick=earliest(lambda g:g['empty_library']),
            detection_boundary_tick=definition['lawful_detection_boundary_tick'],
            successful_prefix_branches=sum(g['prefix_success'] for g in case_groups),
            successful_retained_branches=sum(g['retain_success'] for g in case_groups),
            contact_prefix_branches=sum(g['prefix_contact'] for g in case_groups),
            contact_retained_branches=sum(g['retain_contact'] for g in case_groups)))
    assert len(groups)==sum(p['probe_states'] for p in phases)==39
    assert len(branches)==sum(p['actual_branches'] for p in phases)
    intervals=sum(p['actual_physical_intervals'] for p in phases)
    assert intervals==sum(p['actual_reference_intervals']+p['actual_branch_intervals'] for p in phases)
    scalar_branches=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in branches]
    csv_write(output/'boundary_summary.csv',groups)
    csv_write(output/'branch_summary.csv',scalar_branches)
    csv_write(output/'prefix_retention_pairs.csv',pairs)
    csv_write(output/'case_summary.csv',cases)
    save(output/'branch_diagnostics.json',branches)
    save(output/'reference_outcomes.json',references)
    # Compare lawful encoded candidates in the two selected hidden-presence aliases.
    a=cfg['jobs'][0];b=next(j for j in cfg['jobs'] if j['role']=='paired_hidden_presence_success')
    aliases=[]
    for tick in a['probe_ticks']:
        first=read(root/'pilot_v1'/a['case']['id']/a['profile']/f'group_{tick}.json')
        second=read(root/'remainder_v1'/b['case']['id']/b['profile']/f'group_{tick}.json')
        aliases.append(dict(tick=tick,t=tick*dt,
            state_equal=bool(np.array_equal(first['state'],second['state'])),
            context_equal=bool(np.array_equal(first['x'],second['x'])),
            candidate_descriptors_equal=bool(np.array_equal(first['descriptors'],second['descriptors'])),
            detected_present=first['lawful_detected_ever'],detected_absent=second['lawful_detected_ever'],
            present_eligible=first['eligible_first_families'],absent_eligible=second['eligible_first_families']))
    csv_write(output/'paired_presence_aliases.csv',aliases)
    by_mode=[]
    for mode in cfg['modes']:
        rows=[r for r in branches if r['mode']==mode]
        counts=Counter(r['outcome'] for r in rows)
        by_mode.append(dict(mode=mode,branches=len(rows),
            **{key:counts[key] for key in ['success','contact','timeout','conservative_flag_only','unresolved_flag']},
            first_lost_check_count=sum(r['first_lost_check'] is not None for r in rows),
            mean_waiting_s=float(np.mean([r['waiting_s'] for r in rows])),
            mean_conditional_duration_s=float(np.mean([r['steps']*dt for r in rows]))))
    csv_write(output/'mode_summary.csv',by_mode)
    result=dict(state='completed',postselected_development_diagnosis=True,
        source_histories=len(cfg['jobs']),unique_map_groups=len({r['map_group'] for r in cases}),
        probe_states=len(groups),empty_probe_states=sum(g['empty_library'] for g in groups),
        nonempty_probe_states=sum(not g['empty_library'] for g in groups),
        actual_reference_replays=sum(p['actual_reference_replays'] for p in phases),
        actual_reference_intervals=sum(p['actual_reference_intervals'] for p in phases),
        actual_branch_rollouts=len(branches),actual_branch_intervals=sum(p['actual_branch_intervals'] for p in phases),
        actual_physical_intervals=intervals,reference_outcomes=dict(Counter(r['outcome'] for r in references)),
        mode_summary=by_mode,matched_prefix_retain_pairs=len(pairs),
        retain_success_gained=sum(r['retain_success_gained'] for r in pairs),
        retain_success_lost=sum(r['retain_success_lost'] for r in pairs),
        retain_contact_added=sum(r['retain_contact_added'] for r in pairs),
        retain_contact_removed=sum(r['retain_contact_removed'] for r in pairs),
        cases=cases,max_replay_physical_error=max(p['maximum_replay_error'] for p in phases),
        maximum_accepted_application_error=max(r['application_check']['maximum_accepted_application_error'] for r in branches),
        maximum_used_committed_input_error=max(r['maximum_used_committed_input_error'] for r in branches),
        maximum_used_plan_state_error=max(r['maximum_used_plan_state_error'] for r in branches),
        application_check_passed=True,independent_test=False,persistent_certificate_coverage=0,
        online_hidden_truth_used=False,scientific_goal_achieved=False,new_actor_updates=0,
        new_sac_training_steps=0,new_gpu_optimizer_updates=0,new_simulation_intervals_for_analysis=0,
        config_sha256=sha(args.config),source_sha256={__file__:sha(__file__)})
    save(output/'completed.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
