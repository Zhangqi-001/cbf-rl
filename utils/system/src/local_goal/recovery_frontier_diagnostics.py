"""Explain deadline cancellations, post-handoff contacts and hidden aliases."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop_analysis import raw
from .branch_contact import static_separation_batch
from .scenes import scene
from src.unstructured_v1.geometry import Map
from src.stage2b.motion import move_batch, rectangle_circle_gaps


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--root',required=True)
    parser.add_argument('--analysis',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg,root,output=read(args.config),Path(args.root),Path(args.output)
    analysis=Path(args.analysis)
    assert read(analysis/'completed.json')['state']=='completed'
    base=read(cfg['base_config'])
    rows=read(analysis/'branch_diagnostics.json')
    output.mkdir(parents=True,exist_ok=False)
    losses=[]
    contacts=[]
    for row in rows:
        if row['first_lost_check']:
            loss=row['first_lost_check']
            records=raw(row)
            record=records[loss['tick']-row['tick']]
            check=loss['check']
            losses.append(dict(case_id=row['case_id'],profile=row['profile'],start_tick=row['tick'],
                first=row['first'],mode=row['mode'],outcome=row['outcome'],loss_tick=loss['tick'],
                loss_s=loss['tick']*base['dt'],executor_deadline_miss=not check['executor_ok'],
                plan_still_valid=check['valid'],plan_reason=check['reason'],
                executor_ms=record['timing']['executor_ms'],margin=check.get('full'),
                remaining_intervals=check['remaining_intervals'],trace=row['trace']))
        if not row['contact']:
            continue
        records=raw(row)
        map_=Map(scene(row['map_group']%3,row['map_group'])[0],base['world'])
        found=None
        min_static=float('inf')
        min_dynamic=float('inf')
        for index,segment in enumerate(records[-1]['actuation_segments']):
            fractions=np.linspace(0.,1.,1001)
            states=move_batch(np.asarray(segment['state']),np.asarray(segment['action']),
                base['sub_dt']*fractions,base['vmax'])
            static=static_separation_batch(map_,states,base['vehicle_length'],base['vehicle_width'])
            before,after=np.asarray(segment['target_before_evaluator']),np.asarray(segment['target_evaluator'])
            targets=before+fractions[:,None]*(after-before)
            dynamic=rectangle_circle_gaps(states,targets,base['target_radius'],base['vehicle_length'],base['vehicle_width'])
            min_static=min(min_static,float(static.min()))
            min_dynamic=min(min_dynamic,float(dynamic.min()))
            ids=np.flatnonzero(np.minimum(static,dynamic)<=0)
            if len(ids) and found is None:
                j=int(ids[0])
                found=dict(contact_sample_s=records[-1]['t']+base['sub_dt']*(index+fractions[j]),
                    sample_resolution_s=base['sub_dt']/1000,
                    contact_state=states[j].tolist(),target_offline_truth=targets[j].tolist(),
                    static_gap_at_contact=float(static[j]),dynamic_gap_at_contact=float(dynamic[j]))
        assert found is not None
        contacts.append(dict(case_id=row['case_id'],profile=row['profile'],start_tick=row['tick'],
            first=row['first'],name=row['name'],suffix=row['suffix'],mode=row['mode'],
            plan_end_s=row['plan_end_tick']*base['dt'],
            handoff_dispatch_s=row['handoff_dispatch_tick']*base['dt'],
            contact_after_original_absolute_expiry=found['contact_sample_s']>=row['plan_end_tick']*base['dt'],
            contact_after_frontier_handoff=found['contact_sample_s']>=row['handoff_dispatch_tick']*base['dt'],
            frontier_dispatch_active_at_contact=records[-1]['timing']['recovery_frontier']['used'],
            final_continuous_near_rest_s=row['final_continuous_near_rest_s'],
            minimum_terminal_static_gap=min_static,minimum_terminal_dynamic_gap=min_dynamic,
            **found,trace=row['trace'],trace_sha256=row['trace_sha256']))
    csv_write(output/'deadline_cancellations.csv',losses)
    save(output/'contact_events.json',contacts)
    csv_write(output/'contact_events.csv',[{k:v for k,v in r.items() if not isinstance(v,list)} for r in contacts])
    present=read(root/'pilot_v1/mfuture_23032004_1/trace_frozen/group_24.json')
    absent=read(root/'remainder_v1/mfuture_23032004_0/trace_frozen/group_24.json')
    assert np.array_equal(present['x'],absent['x']) and np.array_equal(present['descriptors'],absent['descriptors'])
    aliases=[]
    for a in present['outcomes']:
        b=next(r for r in absent['outcomes'] if r['first']==a['first'] and r['mode']==a['mode'])
        aliases.append(dict(tick=24,first=a['first'],name=a['name'],mode=a['mode'],
            lawful_inputs_equal=True,present_success=a['success'],absent_success=b['success'],
            present_contact=a['contact'],absent_contact=b['contact'],
            present_collision_class=a['collision_class'],absent_collision_class=b['collision_class'],
            present_timeout=a['timeout'],absent_timeout=b['timeout'],
            present_trace=a['trace'],absent_trace=b['trace']))
    csv_write(output/'same_observation_branch_outcomes.csv',aliases)
    result=dict(state='completed',new_simulation_intervals=0,new_optimizer_updates=0,
        cancelled_retained_branches=len(losses),
        cancellation_reasons=dict(Counter('executor_deadline_miss' if r['executor_deadline_miss'] else r['plan_reason'] for r in losses)),
        unique_case_profile_loss_boundaries=len({(r['case_id'],r['profile'],r['loss_tick']) for r in losses}),
        plan_still_valid_at_cancellation=sum(r['plan_still_valid'] for r in losses),
        branch_contacts=len(contacts),contacts_at_rest=sum(r['contact_state'][3]==0. for r in contacts),
        contacts_after_handoff=sum(r['contact_after_frontier_handoff'] for r in contacts),
        retained_contacts_after_absolute_expiry=sum(r['mode']=='retain' and r['contact_after_original_absolute_expiry'] for r in contacts),
        alias_comparisons=len(aliases),alias_branches_with_different_success=sum(r['present_success']!=r['absent_success'] for r in aliases),
        alias_joint_success_branches=sum(r['present_success'] and r['absent_success'] for r in aliases),
        online_hidden_truth_used=False,independent_test=False,scientific_goal_achieved=False,
        source_sha256={__file__:sha(__file__)})
    save(output/'completed.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
