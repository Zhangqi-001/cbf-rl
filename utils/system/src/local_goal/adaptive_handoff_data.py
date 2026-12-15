"""Actual task-aware handoff continuations from the frozen diagnostic plans."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read, save, sha, load_base
from .adaptive_handoff import AdaptiveHandoffEnv
from .anchored_fallback_value import ArraySelector
from .anchored_closed_loop_analysis import raw
from .recovery_frontier_data import clone
from .remainder_release_data import error, run
from .intervention_data import outcome, write_trace
from .plan_retention import FinitePlan
from .task_recourse import FrozenController
from .queue_application_check import verify_application
from .expanded_intervention_benchmark import warm_worker
from .exact_cache import install
from src.stage4b.evaluate import script_for


def job(definition,cfg,output):
    install()
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    case,profile=definition['case'],definition['profile']
    base=read(cfg['base_config'])
    root=Path(output)/case['id']/profile
    root.mkdir(parents=True,exist_ok=False)
    assert sha(definition['source_row'])==definition['source_row_sha256']
    source=read(definition['source_row'])
    saved=raw(source)
    controller=FrozenController(load_base('cuda'))
    selector=ArraySelector(cfg['source_policy']['checkpoint'])
    script,script_path=script_for(base,case,profile)
    AdaptiveHandoffEnv.parameters=cfg['parameters']
    env=AdaptiveHandoffEnv(base,'frozen_sac',controller,script=script)
    env.conditional_selector=selector
    controller.env=env
    env.reset(options=dict(case_seed=case['seed'],dynamic_seed=case['dynamic_seed']))
    snapshots={}
    probe_ticks={g['tick'] for g in definition['initial_groups']}
    reference=[]
    began=perf_counter()
    try:
        while True:
            if env.tick in probe_ticks:
                snapshots[env.tick]=clone(env)
            _,_,done,truncated,_=env.transition()
            reference.append(env.last_record)
            if done or truncated:
                break
        assert error(reference,saved)==0.
        assert set(snapshots)==probe_ticks
        reference_path,digest=write_trace(root/'reference.jsonl.gz',reference)
        reference_label=outcome(env,reference,cfg['minimum_macro_dispatches'])
        assert reference_label['contact']==source['geometric_contact']
        save(root/'reference_outcome.json',dict(reference_label,trace=reference_path,trace_sha256=digest,replay_error=0.))
        count=intervals=0
        comparisons=[]
        for group_definition in definition['initial_groups']:
            assert sha(group_definition['path'])==group_definition['sha256']
            group=read(group_definition['path'])
            snapshot=snapshots[group['tick']]
            selected=[]
            for candidate in group['candidate_library']:
                spec=candidate['full_plan']
                if spec is None:
                    continue
                first=candidate['first']
                plan=FinitePlan(spec['tick'],np.asarray(spec['path']),np.asarray(spec['controls']),
                    'optional_intervention',spec['first'],spec['suffix'])
                assert plan.end_tick==spec['end_tick']
                baseline=next(r for r in group['outcomes'] if r['first']==first and r['mode']=='retain')
                baseline_records=raw(baseline)
                for mode in cfg['modes']:
                    branch=clone(snapshot)
                    branch.set_handoff(plan,mode)
                    records=run(branch)
                    prefix_count=min(len(records),len(baseline_records),cfg['minimum_macro_dispatches']+1)
                    parity=error(records[:prefix_count],baseline_records[:prefix_count])
                    assert parity==0.,(case['id'],group['tick'],first,mode,parity)
                    assert records[0]['physical_input']==reference[group['tick']]['physical_input']
                    assert records[0]['state_after']==reference[group['tick']]['state_after']
                    for record in records:
                        check=record['timing']['adaptive_handoff']
                        if check['used']:
                            assert check['check']['valid'] and check['executor_ok']
                            assert check['check']['committed_input_error']<=1e-8
                            assert not record['timing']['planner_accepted']
                            assert not record['timing']['executor_deadline_miss']
                            assert not record['timing']['selected_finite']
                            assert not record['timing']['remaining_window_valid']
                    label=outcome(branch,records,cfg['minimum_macro_dispatches'])
                    application=verify_application(records,base)
                    assert application['applied_or_legitimately_rejected']
                    trace,digest=write_trace(root/f't{group["tick"]}_{first}_{mode}.jsonl.gz',records)
                    events=[dict(tick=group['tick']+i,**r['timing']['adaptive_handoff']) for i,r in enumerate(records)
                        if r['timing']['adaptive_handoff'].get('new_plan') or
                           r['timing']['adaptive_handoff'].get('original_release') or
                           (r['timing']['adaptive_handoff'].get('requested') and not r['timing']['adaptive_handoff'].get('used'))]
                    label.update(first=first,name=candidate['name'],suffix=spec['suffix'],mode=mode,
                        trace=trace,trace_sha256=digest,application_check=application,
                        initial_committed_prefix_error=parity,initial_matched_physical_intervals=prefix_count,
                        handoff_events=events,initial_tick=group['tick'],
                        replan_events=sum(r.get('new_plan',False) for r in events),
                        original_release_events=sum(r.get('original_release',False) for r in events),
                        new_finite_dispatches=sum(r['timing']['adaptive_handoff']['used'] for r in records),
                        delta_utility_vs_retained=label['utility']-baseline['utility'])
                    selected.append(label)
                    count+=1
                    intervals+=len(records)
                    save(root/'progress.json',dict(state='running',tick=group['tick'],
                        actual_conditional_branches=count,reference_intervals=len(reference),branch_intervals=intervals))
                    branch.close()
            save(root/f'group_{group["tick"]}.json',dict(case_id=case['id'],profile=profile,map_group=case['map_group'],
                role=definition['role'],tick=group['tick'],source_group=group_definition,
                reference_outcomes_reused=group['outcomes'],outcomes=selected,
                independent_test=False,online_hidden_truth_used=False,persistent_certified=False))
            summary=dict(tick=group['tick'],initial_families=group['eligible_first_families'],
                actual_conditional_branches=len(selected),
                success={mode:sum(r['success'] for r in selected if r['mode']==mode) for mode in cfg['modes']},
                contact={mode:sum(r['contact'] for r in selected if r['mode']==mode) for mode in cfg['modes']})
            comparisons.append(summary)
            print(dict(case_id=case['id'],profile=profile,**summary),flush=True)
            snapshot.close()
        result=dict(state='completed',case_id=case['id'],profile=profile,map_group=case['map_group'],
            role=definition['role'],initial_states=len(comparisons),actual_reference_replays=1,
            actual_reference_intervals=len(reference),actual_conditional_branches=count,
            actual_branch_intervals=intervals,actual_physical_intervals=len(reference)+intervals,
            maximum_replay_error=0.,maximum_initial_prefix_error=0.,
            reference_outcome=reference_label,groups=comparisons,latency_sha256=sha(script_path),
            new_actor_updates=0,new_sac_training_steps=0,new_gpu_optimizer_updates=0,
            independent_test=False,online_hidden_truth_used=False,wall_s=perf_counter()-began)
        save(root/'completed.json',result)
        return result
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--part',choices=['pilot','remainder'],required=True)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    cfg,root=read(args.config),Path(args.output)
    assert cfg['local_gpu_only'] and not cfg['online_hidden_truth_used'] and not cfg['independent_test']
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    assert sha(cfg['source_policy']['checkpoint'])==cfg['source_policy']['checkpoint_sha256']
    assert sha(Path(cfg['previous_root'])/'release_manifest.json')==cfg['previous_manifest_sha256']
    sources=[__file__,'src/local_goal/adaptive_handoff.py','src/local_goal/recovery_frontier_data.py',
        'src/local_goal/conditional_fallback.py','src/local_goal/final_fallback_release.py',
        'src/local_goal/final_fallback_clock.py','src/local_goal/original_backup_remainder.py',
        'src/local_goal/plan_retention.py','src/local_goal/intervention.py','src/local_goal/window_chain.py']
    selected=[j for j in cfg['jobs'] if j['part']==args.part]
    if args.resume:
        declaration=read(root/'declaration.json')
        assert declaration['config_sha256']==sha(args.config)
        assert all(sha(p)==h for p,h in declaration['source_sha256'].items())
    else:
        root.mkdir(parents=True,exist_ok=False)
        save(root/'declaration.json',dict(timestamp=datetime.now(timezone.utc).isoformat(),
            config_sha256=sha(args.config),source_sha256={p:sha(p) for p in sources},
            argv=[sys.executable,'-X','utf8',*sys.argv],part=args.part,jobs=len(selected),
            local_gpu_only=True,remote_connections=0,independent_test=False,new_actor_updates=0))
    completed=[]
    tasks=[]
    for definition in selected:
        folder=root/definition['case']['id']/definition['profile']
        if args.resume and (folder/'completed.json').exists():
            completed.append(read(folder/'completed.json'))
        else:
            assert not folder.exists(),'Preserve a partial job; resume only complete jobs'
            tasks.append(definition)
    context=multiprocessing.get_context('spawn')
    lock=context.Lock()
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks)) if tasks else 1,
            mp_context=context,initializer=warm_worker,initargs=(lock,str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,j,cfg,str(root)) for j in tasks]):
            completed.append(future.result())
            save(root/'jobs.json',completed)
            save(root/'status.json',dict(state='running',completed=len(completed),expected=len(selected),
                actual_conditional_branches=sum(r['actual_conditional_branches'] for r in completed),
                actual_physical_intervals=sum(r['actual_physical_intervals'] for r in completed)))
    result=dict(state='completed',jobs=len(completed),initial_states=sum(r['initial_states'] for r in completed),
        actual_reference_replays=len(completed),actual_reference_intervals=sum(r['actual_reference_intervals'] for r in completed),
        actual_conditional_branches=sum(r['actual_conditional_branches'] for r in completed),
        actual_branch_intervals=sum(r['actual_branch_intervals'] for r in completed),
        actual_physical_intervals=sum(r['actual_physical_intervals'] for r in completed),
        maximum_replay_error=0.,maximum_initial_prefix_error=0.,new_gpu_optimizer_updates=0,
        new_actor_updates=0,new_sac_training_steps=0,independent_test=False,scientific_goal_achieved=False)
    save(root/'jobs.json',completed)
    save(root/'completed.json',result)
    save(root/'status.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
