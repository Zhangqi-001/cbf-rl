"""Fresh map-disjoint actual fallback states and paired physical futures.

The original safety executor is inherited without edits. Simulator truth and
future seeds occur only in the evaluator; online features are unchanged.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read, save, sha, load_base
from .conditional_fallback import ConditionalFallbackEnv
from .exact_cache import install
from .expanded_intervention_benchmark import warm_worker
from .intervention_data import outcome, write_trace
from .queue_application_check import verify_application
from .remainder_release_data import clone, run, error
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def job(case, profile, cfg, output):
    install()
    import torch
    torch.set_num_threads(1)
    base = read(cfg['base_config'])
    root = Path(output)/case['id']/profile
    root.mkdir(parents=True,exist_ok=False)
    script,_ = script_for(base,case,profile)
    controller = FrozenController(load_base('cuda'))
    env = ConditionalFallbackEnv(base,'frozen_sac',controller,script=script)
    controller.env = env
    options = dict(case_seed=case['seed'],dynamic_seed=case['dynamic_seed'])
    env.reset(options=options)
    began = perf_counter()
    reference = run(env)
    baseline = outcome(env,reference,12)
    reference_path,reference_hash = write_trace(root/'reference.jsonl.gz',reference)
    event = copy.deepcopy(env.choice_event)
    feature = copy.deepcopy(env.conditional_event)
    intervals,rollouts,prefix_count = len(reference),0,0
    branch_intervals = 0
    futures = []
    if event is not None:
        tick = event['tick']
        env.reset(options=options)
        prefix = []
        while env.tick < tick:
            env.transition()
            prefix.append(env.last_record)
        assert error(prefix,reference[:tick])==0.
        prefix_count = len(prefix)
        intervals += prefix_count
        snapshot = clone(env)
        future_count = cfg['conditional_futures'] if case['target_present'] else 1
        for future in range(future_count):
            future_seed = None if future==0 else cfg['future_seed']+31*case['seed']+17*tick+100003*future
            outcomes = []
            for choice in range(5):
                branch = clone(snapshot)
                branch.forced_choice = choice
                if future_seed is not None:
                    branch.truth_rng = np.random.default_rng(future_seed)
                assert np.array_equal(branch.ego,snapshot.ego)
                assert np.array_equal(branch.target,snapshot.target)
                records = run(branch)
                intervals += len(records)
                branch_intervals += len(records)
                rollouts += 1
                assert branch.conditional_event['x']==feature['x']
                assert branch.conditional_event['descriptors']==feature['descriptors']
                assert records[0]['physical_input']==reference[tick]['physical_input']
                assert records[0]['state_after']==reference[tick]['state_after']
                if future==choice==0:
                    assert error(records,reference[tick:])==0.
                label = outcome(branch,records,12)
                label.update(candidate=choice,
                    scheduled_remaining_steps=sum(r['timing']['remaining_window_valid'] for r in records),
                    selected_full_steps=sum(r['timing']['selected_finite'] for r in records),
                    actual_hold_ticks=branch.choice_event['hold_ticks'],
                    application_check=verify_application(records,base),
                    reused_prior_continuation=False)
                trace,digest = write_trace(root/f'future_{future}_choice_{choice}.jsonl.gz',records)
                label.update(trace=trace,trace_sha256=digest)
                outcomes.append(label)
                branch.close()
            future_record = dict(future_index=future,evaluator_future_rng_seed=future_seed,outcomes=outcomes)
            futures.append(future_record)
            save(root/f'future_{future}_outcomes.json',future_record)
        snapshot.close()
        save(root/'group.json',dict(case_id=case['id'],map_group=case['map_group'],
            profile=profile,data_split=case['data_split'],geometry_sha256=case['geometry_sha256'],
            probe_tick=tick,x=feature['x'],descriptors=feature['descriptors'],
            original_x=event['x'],original_descriptors=event['descriptors'],
            target_present_evaluator_only=case['target_present'],
            detected_at_choice=event['detected_ever'],futures=futures,
            feature_wall_ms=feature['feature_ms'],online_hidden_truth_used=False,
            reference_trace=reference_path,reference_sha256=reference_hash))
    env.close()
    result = dict(case_id=case['id'],map_group=case['map_group'],data_split=case['data_split'],
        profile=profile,eligible=event is not None,actual_reference_episodes=1,
        actual_continuation_rollouts=rollouts,actual_physical_intervals=intervals,
        actual_replay_prefix_intervals=prefix_count,reference_intervals=len(reference),
        actual_branch_intervals=branch_intervals,reused_prior_intervals=0,
        original_noop_physical_error=0.,reference_trace=reference_path,
        reference_sha256=reference_hash,baseline=baseline,wall_s=perf_counter()-began)
    save(root/'completed.json',result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--part',choices=['pilot','remainder'],required=True)
    args = parser.parse_args()
    cfg,root = read(args.config),Path(args.output)
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    assert cfg['local_gpu_only'] and not cfg['online_hidden_truth_used'] and not cfg['independent_test']
    root.mkdir(parents=True,exist_ok=False)
    cases = [c for c in cfg['data_cases'] if (c['map_group']<23010002)==(args.part=='pilot')]
    assert cases
    if args.part=='pilot':
        assert all(c['data_split']=='training' for c in cases)
    sources = [__file__,'src/local_goal/conditional_fallback.py',
        'src/local_goal/final_fallback_release.py','src/local_goal/final_fallback_clock.py',
        'src/local_goal/remainder_release_data.py','src/local_goal/original_backup_remainder.py']
    save(root/'declaration.json',dict(config=args.config,config_sha256=sha(args.config),
        source_sha256={p:sha(p) for p in sources},argv=[sys.executable,'-X','utf8',*sys.argv],
        part=args.part,local_gpu_only=True,remote_connections=0,independent_test=False,
        data_collection_only=True,new_actor_updates=0,future_semantics=cfg['future_semantics']))
    tasks = [(c,p,cfg,str(root)) for c in cases for p in cfg['data_profiles']]
    ctx = multiprocessing.get_context('spawn')
    lock = ctx.Lock()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx,
            initializer=warm_worker,initargs=(lock,str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,*t) for t in tasks]):
            r = future.result()
            results.append(r)
            print({k:r[k] for k in ['case_id','profile','eligible','actual_continuation_rollouts','actual_physical_intervals','wall_s']},flush=True)
            save(root/'status.json',dict(state='running',completed=len(results),expected=len(tasks),
                actual_physical_intervals=sum(r['actual_physical_intervals'] for r in results)))
    completed = dict(state='completed',jobs=len(results),eligible_groups=sum(r['eligible'] for r in results),
        actual_reference_episodes=len(results),
        actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in results),
        actual_physical_intervals=sum(r['actual_physical_intervals'] for r in results),
        actual_replay_prefix_intervals=sum(r['actual_replay_prefix_intervals'] for r in results),
        actual_reference_intervals=sum(r['reference_intervals'] for r in results),
        actual_branch_intervals=sum(r['actual_branch_intervals'] for r in results),
        reused_prior_intervals=0,original_noop_physical_error=0.,
        new_full_start_candidate_policy_evaluation_episodes=0,new_actor_updates=0,
        independent_test=False,scientific_goal_achieved=False)
    assert completed['actual_physical_intervals']==sum(completed[k] for k in [
        'actual_replay_prefix_intervals','actual_reference_intervals','actual_branch_intervals'])
    save(root/'jobs.json',results)
    save(root/'completed.json',completed)
    save(root/'status.json',completed)
    print(completed,flush=True)


if __name__=='__main__':
    main()
