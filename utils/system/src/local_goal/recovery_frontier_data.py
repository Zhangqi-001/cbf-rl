"""Replay saved failures and execute lawful alternatives at declared boundaries."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read, save, sha, load_base
from .recovery_frontier import RecoveryFrontierEnv
from .anchored_fallback_value import ArraySelector
from .anchored_closed_loop_analysis import raw
from .remainder_release_data import error, run
from .intervention import candidate_bank, checked_plan, context, NAMES
from .intervention_data import outcome, write_trace
from .task_recourse import FrozenController
from .queue_application_check import verify_application
from .expanded_intervention_benchmark import warm_worker
from .exact_cache import install
from src.stage4b.evaluate import script_for


def clone(env):
    shared = [env.callback.model, env.conditional_selector.model,
              env.cfg, env.map, env.graph, env.navigator, env.delay_script]
    other = copy.deepcopy(env, {id(x):x for x in shared})
    other.callback.env = other
    assert other.planner.owner is other and other.planner.callback is other.callback
    return other


def job(definition, cfg, output):
    install()
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    case, profile = definition['case'], definition['profile']
    base = read(cfg['base_config'])
    root = Path(output)/case['id']/profile
    root.mkdir(parents=True, exist_ok=False)
    assert sha(definition['source_row']) == definition['source_row_sha256']
    saved = read(definition['source_row'])
    saved_records = raw(saved)
    assert sha(cfg['source_policy']['checkpoint']) == cfg['source_policy']['checkpoint_sha256']
    controller = FrozenController(load_base('cuda'))
    selector = ArraySelector(cfg['source_policy']['checkpoint'])
    script, script_path = script_for(base, case, profile)
    env = RecoveryFrontierEnv(base, 'frozen_sac', controller, script=script)
    env.conditional_selector = selector
    controller.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    snapshots, reference = [], []
    began = perf_counter()
    try:
        while True:
            if env.tick in definition['probe_ticks']:
                snapshots.append(clone(env))
            _, _, done, truncated, _ = env.transition()
            reference.append(env.last_record)
            if done or truncated:
                break
        assert len(snapshots) == len(definition['probe_ticks'])
        parity = error(reference, saved_records)
        assert parity == 0., (case['id'], profile, parity)
        reference_path, reference_hash = write_trace(root/'reference.jsonl.gz', reference)
        reference_label = outcome(env, reference, cfg['parameters']['moving_prefix_ticks'])
        save(root/'reference_outcome.json', dict(reference_label, trace=reference_path,
             trace_sha256=reference_hash, physical_error_vs_saved=parity))
        branches, branch_intervals, groups = 0, 0, []
        for snapshot in snapshots:
            tick = snapshot.tick
            packed = candidate_bank(snapshot, cfg['parameters'], full=True)
            labels = []
            noop = outcome(env, reference[tick:], cfg['parameters']['moving_prefix_ticks'])
            plans = {}
            for a in range(len(NAMES)):
                plan = checked_plan(snapshot, packed, a, cfg['parameters'])
                if plan is not None:
                    plans[a] = plan
                labels.append(dict(first=a, name=NAMES[a],
                    prefix_finite=packed['descriptions'][a]['prefix_finite'],
                    finite_suffixes=int(packed['pack']['finite'][a].sum()),
                    legacy_cost=packed['descriptions'][a]['legacy_cost'],
                    full_plan=None if plan is None else dict(tick=plan.tick,end_tick=plan.end_tick,
                        first=plan.first,suffix=plan.suffix,path=plan.path.tolist(),controls=plan.controls.tolist())))
            selected = []
            for a, plan in plans.items():
                for mode in cfg['modes']:
                    branch = clone(snapshot)
                    branch.set_frontier(copy.deepcopy(plan), mode, cfg['parameters']['moving_prefix_ticks'])
                    records = run(branch)
                    assert records[0]['physical_input'] == reference[tick]['physical_input']
                    assert records[0]['state_after'] == reference[tick]['state_after']
                    for r in records:
                        check = r['timing']['recovery_frontier']
                        if check['used']:
                            assert check['valid'] and check['executor_ok']
                            assert check['committed_input_error'] <= 1e-8
                            assert not r['timing']['planner_accepted']
                            assert not r['timing']['executor_deadline_miss']
                            assert not r['timing']['remaining_window_valid']
                            assert not r['timing']['selected_finite']
                    label = outcome(branch, records, cfg['parameters']['moving_prefix_ticks'])
                    trace, digest = write_trace(root/f't{tick}_{a}_{mode}.jsonl.gz', records)
                    label.update(first=a,name=NAMES[a],suffix=plan.suffix,mode=mode,
                        plan_end_tick=plan.end_tick,trace=trace,trace_sha256=digest,
                        delta_utility=label['utility']-noop['utility'],
                        committed_first_interval_unchanged=True,
                        frontier_used_steps=sum(r['timing']['recovery_frontier']['used'] for r in records),
                        full_original_horizon_checked_steps=sum(r['timing']['recovery_frontier'].get('used',False) and
                            r['timing']['recovery_frontier'].get('full_original_horizon_covered',False) for r in records),
                        first_lost_check=next((dict(tick=tick+i,check=r['timing']['recovery_frontier']) for i,r in enumerate(records)
                            if r['timing']['recovery_frontier'].get('requested',False) and not r['timing']['recovery_frontier'].get('used',False)),None),
                        application_check=verify_application(records,base))
                    assert label['application_check']['applied_or_legitimately_rejected']
                    selected.append(label)
                    branches += 1
                    branch_intervals += len(records)
                    save(root/'progress.json', dict(state='running',probe_tick=tick,
                        reference_intervals=len(reference),actual_branches=branches,branch_intervals=branch_intervals))
                    branch.close()
            group = dict(case_id=case['id'],profile=profile,map_group=case['map_group'],role=definition['role'],
                tick=tick,state=snapshot.ego.tolist(),committed_input=packed['current'].tolist(),
                lawful_detected_ever=snapshot.belief.detected_ever,active_support_edges=len(snapshot.belief.active),
                x=context(snapshot).tolist(),descriptors=packed['descriptors'].tolist(),
                candidate_library=labels,eligible_first_families=len(plans),
                noop=dict(noop,reused_reference_suffix=True,trace=reference_path,trace_sha256=reference_hash,trace_start=tick),
                outcomes=selected,online_hidden_truth_used=False,persistent_certified=False,
                simulator_truth_for_outcome_labels_only=True)
            save(root/f'group_{tick}.json',group)
            groups.append(dict(tick=tick,eligible_first_families=len(plans),actual_branches=len(selected),
                successful_branches=sum(r['success'] for r in selected),
                contact_free_branches=sum(not r['contact'] for r in selected),
                successful_prefix_branches=sum(r['success'] and r['mode']=='prefix' for r in selected),
                successful_retained_branches=sum(r['success'] and r['mode']=='retain' for r in selected)))
            print(dict(case_id=case['id'],profile=profile,**groups[-1]),flush=True)
            snapshot.close()
        result = dict(state='completed',case_id=case['id'],profile=profile,map_group=case['map_group'],
            role=definition['role'],reference_intervals=len(reference),actual_branches=branches,
            branch_intervals=branch_intervals,actual_physical_intervals=len(reference)+branch_intervals,
            replay_physical_error=parity,reference_outcome=reference_label,groups=groups,
            new_actor_updates=0,new_sac_training_steps=0,new_gpu_optimizer_updates=0,
            local_gpu_only=True,independent_test=False,persistent_certificate_coverage=0,
            online_hidden_truth_used=False,wall_s=perf_counter()-began,
            source_row=definition['source_row'],source_row_sha256=definition['source_row_sha256'],
            latency_sha256=sha(script_path))
        save(root/'completed.json',result)
        return result
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--part',choices=['pilot','remainder'],required=True)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    cfg,root=read(args.config),Path(args.output)
    assert cfg['local_gpu_only'] and not cfg['online_hidden_truth_used'] and not cfg['independent_test']
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    sources=[__file__,'src/local_goal/recovery_frontier.py','src/local_goal/intervention.py',
        'src/local_goal/window_chain.py','src/local_goal/plan_retention.py',
        'src/local_goal/conditional_fallback.py','src/local_goal/final_fallback_release.py',
        'src/local_goal/final_fallback_clock.py','src/local_goal/original_backup_remainder.py']
    selected=[j for j in cfg['jobs'] if j['part']==args.part]
    completed=[];tasks=[]
    if args.resume:
        declaration=read(root/'declaration.json')
        assert declaration['config_sha256']==sha(args.config)
        assert all(sha(p)==h for p,h in declaration['source_sha256'].items())
    else:
        root.mkdir(parents=True,exist_ok=False)
        save(root/'declaration.json',dict(timestamp=datetime.now(timezone.utc).isoformat(),
            config=args.config,config_sha256=sha(args.config),source_sha256={p:sha(p) for p in sources},
            argv=[sys.executable,'-X','utf8',*sys.argv],part=args.part,jobs=len(selected),
            local_gpu_only=True,remote_connections=0,independent_test=False,new_actor_updates=0,
            purpose='discrete maneuver-library recovery frontier diagnosis, not final policy evaluation'))
    for j in selected:
        folder=root/j['case']['id']/j['profile']
        if args.resume and (folder/'completed.json').exists():
            completed.append(read(folder/'completed.json'))
        else:
            assert not folder.exists(),'Preserve and diagnose a partial job before resuming'
            tasks.append(j)
    ctx=multiprocessing.get_context('spawn')
    lock=ctx.Lock()
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks)) if tasks else 1,mp_context=ctx,
        initializer=warm_worker,initargs=(lock,str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,j,cfg,str(root)) for j in tasks]):
            completed.append(future.result())
            save(root/'jobs.json',completed)
            save(root/'status.json',dict(state='running',completed=len(completed),expected=len(selected),
                actual_branches=sum(r['actual_branches'] for r in completed),
                actual_physical_intervals=sum(r['actual_physical_intervals'] for r in completed)))
    result=dict(state='completed',jobs=len(completed),probe_states=sum(len(r['groups']) for r in completed),
        actual_reference_replays=len(completed),actual_branches=sum(r['actual_branches'] for r in completed),
        actual_reference_intervals=sum(r['reference_intervals'] for r in completed),
        actual_branch_intervals=sum(r['branch_intervals'] for r in completed),
        actual_physical_intervals=sum(r['actual_physical_intervals'] for r in completed),
        maximum_replay_error=max(r['replay_physical_error'] for r in completed),
        new_actor_updates=0,new_sac_training_steps=0,new_gpu_optimizer_updates=0,
        independent_test=False,persistent_certificate_coverage=0,scientific_goal_achieved=False)
    assert result['actual_physical_intervals']==result['actual_reference_intervals']+result['actual_branch_intervals']
    save(root/'jobs.json',completed)
    save(root/'completed.json',result)
    save(root/'status.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
