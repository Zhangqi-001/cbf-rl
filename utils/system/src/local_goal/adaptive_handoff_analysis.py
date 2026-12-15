"""Paired task-aware handoff evidence; reused outcomes are counted separately."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop_analysis import raw
from .queue_application_check import verify_application
from .recovery_frontier_analysis import kind


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--root',required=True)
    parser.add_argument('--parts',nargs='+',default=['pilot_v1','remainder_v1'])
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg,root,output=read(args.config),Path(args.root),Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    base=read(cfg['base_config'])
    rows=[]
    references=[]
    phases=[]
    event_rows=[]
    hook_ms=[]
    build_ms=[]
    checks=[]
    maximum_dispatch_error=0.
    for part in args.parts:
        phase=read(root/part/'completed.json')
        assert phase['state']=='completed'
        phases.append(phase)
        for folder in sorted((root/part).glob('*/*/completed.json')):
            job=read(folder)
            references.append(dict(case_id=job['case_id'],profile=job['profile'],
                actual_intervals=job['actual_reference_intervals'],outcome=kind(job['reference_outcome'])))
            for path in sorted(folder.parent.glob('group_*.json')):
                group=read(path)
                common={k:group[k] for k in ['case_id','profile','map_group','role','tick']}
                for r in group['reference_outcomes_reused']+group['outcomes']:
                    actual=r in group['outcomes']
                    application=r['application_check']
                    assert application['applied_or_legitimately_rejected']
                    label=dict(common,first=r['first'],name=r['name'],suffix=r['suffix'],
                        mode=r['mode'],actual_new_branch=actual,outcome=kind(r),
                        success=r['success'],contact=r['contact'],timeout=r['timeout'],
                        collision_flag=r['collision_flag'],steps=r['steps'],utility=r['utility'],
                        waiting_s=r['waiting_s'],final_goal_distance=r['final_goal_distance'],
                        trace=r['trace'],trace_sha256=r['trace_sha256'],
                        maximum_application_error=application['maximum_accepted_application_error'])
                    rows.append(label)
                    if not actual:
                        continue
                    assert r['initial_committed_prefix_error']==0.
                    records=raw(r)
                    app=verify_application(records,base)
                    assert app['applied_or_legitimately_rejected']
                    checks.append(app)
                    applied=0
                    for i,record in enumerate(records):
                        detail=record['timing']['adaptive_handoff']
                        if detail.get('requested'):
                            hook_ms.append(detail['hook_ms'])
                        if detail.get('candidate_build_ms',0)>0:
                            build_ms.append(detail['candidate_build_ms'])
                        if detail['used']:
                            scheduled=np.asarray(record['timing']['scheduled_action'])
                            command=np.asarray(detail['check']['next_input'])
                            err=float(np.max(abs(scheduled-command)))
                            assert err<=1e-8
                            maximum_dispatch_error=max(maximum_dispatch_error,err)
                            assert detail['check']['valid'] and detail['executor_ok']
                            if i+1<len(records) and records[i+1]['timing']['application_state_error']<=base['stage3e_state_tolerance']:
                                applied+=1
                    label.update(replan_events=r['replan_events'],original_release_events=r['original_release_events'],
                        new_finite_dispatches=r['new_finite_dispatches'],actually_applied_new_plan_inputs=applied)
                    for event in r['handoff_events']:
                        event_rows.append(dict(common,first=r['first'],mode=r['mode'],
                            decision_tick=event['tick'],reason=event['reason'],
                            new_plan=event['new_plan'],original_release=event['original_release'],
                            retained_task_score=event.get('retained_task_score'),
                            original_task_score=event.get('original_task_score'),
                            new_plan_tick=event.get('new_plan_tick'),new_plan_end_tick=event.get('new_plan_end_tick'),
                            candidate_build_ms=event['candidate_build_ms'],hook_ms=event['hook_ms'],
                            final_outcome=kind(r),trace=r['trace']))
    modes=['prefix','retain']+cfg['modes']
    stats=[]
    for mode in modes:
        items=[r for r in rows if r['mode']==mode]
        count=Counter(r['outcome'] for r in items)
        stats.append(dict(mode=mode,conditional_branches=len(items),actual_new_branches=sum(r['actual_new_branch'] for r in items),
            **{key:count[key] for key in ['success','contact','timeout','conservative_flag_only','unresolved_flag']},
            mean_utility=float(np.mean([r['utility'] for r in items])),
            mean_waiting_s=float(np.mean([r['waiting_s'] for r in items])),
            mean_conditional_duration_s=float(np.mean([r['steps']*base['dt'] for r in items])),
            replan_events=sum(r.get('replan_events',0) for r in items),
            original_release_events=sum(r.get('original_release_events',0) for r in items)))
    index={(r['case_id'],r['profile'],r['tick'],r['first'],r['mode']):r for r in rows}
    pairs=[]
    for r in rows:
        if not r['actual_new_branch']:
            continue
        for comparator in ['prefix','retain']:
            b=index[r['case_id'],r['profile'],r['tick'],r['first'],comparator]
            pairs.append(dict(case_id=r['case_id'],profile=r['profile'],map_group=r['map_group'],
                tick=r['tick'],first=r['first'],name=r['name'],mode=r['mode'],comparator=comparator,
                success_gained=r['success'] and not b['success'],success_lost=b['success'] and not r['success'],
                contact_added=r['contact'] and not b['contact'],contact_removed=b['contact'] and not r['contact'],
                utility_difference=r['utility']-b['utility'],outcome=r['outcome'],baseline_outcome=b['outcome'],
                trace=r['trace'],baseline_trace=b['trace']))
    contrasts=[]
    for mode in cfg['modes']:
        for comparator in ['prefix','retain']:
            pp=[r for r in pairs if r['mode']==mode and r['comparator']==comparator]
            contrasts.append(dict(mode=mode,comparator=comparator,pairs=len(pp),
                **{key:sum(r[key] for r in pp) for key in ['success_gained','success_lost','contact_added','contact_removed']},
                mean_utility_difference=float(np.mean([r['utility_difference'] for r in pp]))))
    pilot=all(part=='pilot_v1' for part in args.parts)
    gate=None
    if pilot:
        primary=next(s for s in stats if s['mode']=='adaptive_replan')
        gate=dict(passed=primary['success']>=cfg['pilot_gate']['min_primary_successes'] and
            primary['contact']<=cfg['pilot_gate']['max_primary_contacts'],
            primary='adaptive_replan',successes=primary['success'],contacts=primary['contact'],
            required_successes=cfg['pilot_gate']['min_primary_successes'],max_contacts=cfg['pilot_gate']['max_primary_contacts'],
            replay_and_application_passed=True)
    actual=[r for r in rows if r['actual_new_branch']]
    assert len(actual)==sum(p['actual_conditional_branches'] for p in phases)
    assert sum(r['steps'] for r in actual)==sum(p['actual_branch_intervals'] for p in phases)
    result=dict(state='completed',parts=args.parts,pilot_only=pilot,pilot_gate=gate,
        initial_states=sum(p['initial_states'] for p in phases),initial_plans=len(actual)//len(cfg['modes']),
        actual_reference_replays=len(references),actual_reference_intervals=sum(p['actual_reference_intervals'] for p in phases),
        actual_new_conditional_branches=len(actual),reused_conditional_comparison_rows=len(rows)-len(actual),
        actual_branch_intervals=sum(p['actual_branch_intervals'] for p in phases),
        actual_physical_intervals=sum(p['actual_physical_intervals'] for p in phases),
        mode_summary=stats,contrasts=contrasts,maximum_initial_prefix_error=0.,maximum_replay_error=0.,
        maximum_accepted_application_error=max(r['maximum_accepted_application_error'] for r in checks),
        maximum_dispatch_vs_plan_error=maximum_dispatch_error,
        new_plan_inputs_actually_applied=sum(r['actually_applied_new_plan_inputs'] for r in actual),
        hook_ms_p95=float(np.percentile(hook_ms,95)),hook_ms_p99=float(np.percentile(hook_ms,99)),
        candidate_build_samples=len(build_ms),candidate_build_ms_p95=None if not build_ms else float(np.percentile(build_ms,95)),
        candidate_build_ms_p99=None if not build_ms else float(np.percentile(build_ms,99)),
        timing_scope=cfg['delay_scope'],independent_test=False,online_hidden_truth_used=False,
        new_actor_updates=0,new_sac_training_steps=0,new_gpu_optimizer_updates=0,scientific_goal_achieved=False,
        config_sha256=sha(args.config),source_sha256={__file__:sha(__file__)})
    csv_write(output/'mode_summary.csv',stats)
    csv_write(output/'branch_summary.csv',rows)
    csv_write(output/'paired_outcomes.csv',pairs)
    csv_write(output/'contrasts.csv',contrasts)
    csv_write(output/'handoff_events.csv',event_rows)
    save(output/'reference_replays.json',references)
    save(output/'completed.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
