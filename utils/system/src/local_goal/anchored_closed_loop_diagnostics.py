"""Explain actual contact and sparse model replacements without new simulation."""
import argparse
from pathlib import Path

import numpy as np

from .common import read,save,sha,csv_write
from .anchored_closed_loop_analysis import raw,utility


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--evaluation',required=True)
    p.add_argument('--analysis',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    cfg,root=read(args.config),Path(args.output)
    assert read(Path(args.analysis)/'completed.json')['state']=='completed'
    root.mkdir(parents=True,exist_ok=False)
    dt=read(cfg['base_config'])['dt']
    rows=[read(p) for p in Path(args.evaluation).glob('*/*/rows/*.json')]
    index={(r['method'],r['case_id'],r['profile']):r for r in rows}
    primary=cfg['primary']
    changes=[]
    for r in rows:
        if r['method']!=primary or r['release_choice'] is None:
            continue
        b=index['detected_rule',r['case_id'],r['profile']]
        assert b['release_choice'] is not None
        if r['release_choice']['choice']==b['release_choice']['choice']:
            continue
        choice=r['release_choice']['choice']
        tick=r['release_choice']['tick']
        a_records,b_records=raw(r),raw(b)
        assert np.array_equal(r['conditional_event']['x'],b['conditional_event']['x'])
        assert np.array_equal(r['conditional_event']['descriptors'],b['conditional_event']['descriptors'])
        prefix=max(float(np.abs(np.asarray(a_records[i]['state'])-b_records[i]['state']).max()) for i in range(tick+1))
        first=next((i for i,(a,z) in enumerate(zip(a_records,b_records))
                    if not np.array_equal(a['physical_input'],z['physical_input'])),None)
        d=r['value_predictions']
        changes.append(dict(case_id=r['case_id'],map_group=r['map_group'],profile=r['profile'],
            target_present_offline_only=r['target_present'],choice=choice,baseline_choice=b['release_choice']['choice'],
            tick=tick,t=tick*dt,hold_ticks=r['release_choice']['hold_ticks'],
            detected_at_choice=r['release_choice']['detected_ever'],prefix_maximum_state_difference=prefix,
            first_different_physical_input_tick=first,
            predicted_gain=d['gain'][choice],member_sd=d['uncertainty'][choice],
            decision_score=d['score'][choice],predicted_contact_difference=d['contact_delta'][choice],
            observed_full_start_utility_difference=utility(r)-utility(b),
            primary_success=r['success'],baseline_success=b['success'],
            primary_contact=r['geometric_contact'],baseline_contact=b['geometric_contact'],
            primary_timeout=r['timeout'],baseline_timeout=b['timeout'],
            primary_trace=r['trace'],baseline_trace=b['trace']))
    csv_write(root/'all_model_replacements.csv',changes)
    contacts=read(Path(args.analysis)/'contact_events.json')
    diagnosed=[]
    for c in contacts:
        r=index[c['method'],c['case_id'],c['profile']]
        records=raw(r)
        tick=c['tick']
        # The initial stationary state is excluded by looking backward from
        # contact to the last actual moving interval, not first_rest_s=0.
        moving=[i for i,z in enumerate(records[:tick+1]) if z['state_after'][3]>=.02]
        rest_start=(moving[-1]+1 if moving else 0) if c['stopped_at_contact'] else None
        if rest_start is not None and rest_start<=tick and r['target_present']:
            stop_target=np.asarray(records[rest_start]['actuation_segments'][0]['target_before_evaluator'])
            contact_target=np.asarray(c['target_at_endpoint_offline_only'])
            position=np.asarray(records[rest_start]['state'][:2])
            target_distance_at_stop=float(np.linalg.norm(stop_target-position))
            target_distance_at_contact=float(np.linalg.norm(contact_target-position))
        else:
            target_distance_at_stop=target_distance_at_contact=None
        finite=[i for i,z in enumerate(records[:tick+1]) if z['timing']['selected_finite']]
        diagnosed.append(dict(method=r['method'],case_id=r['case_id'],profile=r['profile'],
            map_group=r['map_group'],contact_tick=tick,contact_time_s=c['t'],
            contact_speed_mps=c['state_at_endpoint'][3],stopped_at_contact=c['stopped_at_contact'],
            continuous_rest_start_s=None if rest_start is None else records[rest_start]['t'],
            continuous_rest_before_contact_s=None if rest_start is None else c['t']-records[rest_start]['t'],
            rest_threshold_mps=.02,
            target_distance_at_rest_start_offline=target_distance_at_stop,
            target_distance_at_contact_from_rest_position_offline=target_distance_at_contact,
            static_endpoint_gap=c['static_endpoint_gap'],dynamic_endpoint_gap=c['dynamic_endpoint_gap'],
            detected_at_contact=c['detected_ever'],truth_support_covered_at_contact=bool(records[tick]['truth_covered']),
            last_fresh_finite_selected_s=records[finite[-1]]['t'] if finite else None,
            contact_next_dispatch_scope=records[tick]['timing']['continuation_scope'],
            contact_physical_input=records[tick]['physical_input'],
            choice_tick=c['choice_tick'],choice=c['choice'],
            original_end_tick=None if r['release_choice'] is None else r['release_choice']['original_end_tick'],
            maximum_application_error=r['application_check']['maximum_accepted_application_error'],
            dynamics_error=r['dynamics_error'],persistent_certified_steps=r['persistent_certified_steps'],
            trace=r['trace'],trace_sha256=r['trace_sha256']))
    csv_write(root/'contact_causal_summary.csv',diagnosed)
    aliases=[]
    seen={}
    for r in sorted([r for r in rows if r['method']==primary],key=lambda r:(r['case_id'],r['profile'])):
        if r['conditional_event'] is None:
            continue
        e=r['conditional_event']
        key=np.asarray(e['x'],dtype=np.float32).tobytes()+np.asarray(e['descriptors'],dtype=np.float32).tobytes()
        seen.setdefault(key,[]).append(r)
    for bucket in seen.values():
        if len({r['target_present'] for r in bucket})<2:
            continue
        aliases.append(dict(members=[dict(case_id=r['case_id'],profile=r['profile'],
            target_present_offline_only=r['target_present'],success=r['success'],contact=r['geometric_contact'],
            choice=r['release_choice']['choice']) for r in bucket],
            conflicting_actual_outcomes=len({(r['success'],r['geometric_contact'],r['timeout']) for r in bucket})>1,
            legal_encoded_inputs_exactly_equal=True))
    save(root/'hidden_presence_aliases.json',aliases)
    timing=[]
    for method in cfg['methods']:
        events=[r['conditional_event'] for r in rows if r['method']==method and r['conditional_event'] is not None]
        duration=[r['feature_ms']+r['inference_ms'] for r in events]
        timing.append(dict(method=method,events=len(events),feature_plus_inference_p95_ms=float(np.percentile(duration,95)),
            feature_plus_inference_p99_ms=float(np.percentile(duration,99)),
            scope='joint first-choice hook under eight-worker load; excludes full servo/observation/executor chain'))
    save(root/'choice_hook_timing.json',timing)
    main_contacts=[r for r in diagnosed if r['method']==primary]
    result=dict(state='completed',model_replacements=len(changes),
        replacement_successes_gained=sum(r['primary_success'] and not r['baseline_success'] for r in changes),
        replacement_successes_lost=sum(r['baseline_success'] and not r['primary_success'] for r in changes),
        replacement_contacts_added=sum(r['primary_contact'] and not r['baseline_contact'] for r in changes),
        all_contact_events=len(diagnosed),primary_contact_events=len(main_contacts),
        primary_contacts_at_rest=sum(r['stopped_at_contact'] for r in main_contacts),
        primary_contacts_after_detection=sum(r['detected_at_contact'] for r in main_contacts),
        primary_minimum_static_contact_gap=min(r['static_endpoint_gap'] for r in main_contacts),
        primary_contact_rest_durations_s=[r['continuous_rest_before_contact_s'] for r in main_contacts],
        primary_contact_support_covered=sum(r['truth_support_covered_at_contact'] for r in main_contacts),
        hidden_presence_alias_groups=len(aliases),
        hidden_presence_alias_groups_with_different_outcomes=sum(r['conflicting_actual_outcomes'] for r in aliases),
        new_simulation_intervals=0,new_optimizer_updates=0,new_actor_updates=0,
        independent_test=False,scientific_goal_achieved=False,source_sha256={__file__:sha(__file__)})
    save(root/'completed.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
