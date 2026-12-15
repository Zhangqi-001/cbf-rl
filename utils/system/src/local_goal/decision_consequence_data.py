"""Paired actual rollouts from pre-transition source snapshots, on local GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, csv_write, load_base
from .decision_consequence import ConsequenceEnv, STATE_DIM, DESCRIPTOR_DIM
from .exact_cache import install
from .expanded_intervention_benchmark import warm_worker
from .intervention_data import outcome, write_trace
from .queue_application_check import verify_application
from .remainder_release_data import clone, run, error
from .route_option_analysis import raw_trace
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def labels(env, records, h):
    result = outcome(env,records,h)
    t = records[min(h,len(records)-1)]['timing']
    handoff = t.get('adaptive_handoff',{})
    result.update(next_dispatch_full_original_window=bool(t['selected_finite']),
        next_dispatch_checked_absolute_segment=bool(handoff.get('used',False)),
        next_dispatch_original_remaining_window=bool(t.get('remaining_window_valid',False)),
        next_dispatch_scope=t['continuation_scope'],
        no_valid_backup_steps=sum(r['timing']['continuation_scope']=='best_effort_no_valid_backup' for r in records),
        first_detection_tick=next((int(round(r['t']/env.cfg['dt'])) for r in records
            if r['timing']['adaptive_entry']['new_lawful_detection']),None),
        application_check=verify_application(records,env.cfg))
    return result


def same_event(a,b):
    assert a['phase'] == b['phase'] and a['original_index'] == b['original_index']
    assert np.array_equal(a['x'],b['x'])
    assert np.array_equal(a['descriptors'],b['descriptors'])
    assert len(a['options']) == len(b['options'])
    for x,y in zip(a['options'],b['options']):
        for field in ['kind','first','suffix','created_tick','end_tick','path','controls']:
            assert x[field] == y[field],field


def job(task,definition,output,validate_default=False):
    install()
    case,profile = task['case'],task['profile']
    cfg = read(definition['base_config'])
    root = Path(output)/case['id']/profile
    root.mkdir(parents=True,exist_ok=False)
    controller = FrozenController(load_base('cuda'))
    class Env(ConsequenceEnv):
        parameters=definition['parameters']
        entry_parameters=definition['entry_parameters']
        choice_method='joint_choice'
    script,script_path = script_for(cfg,case,profile)
    env = Env(cfg,'frozen_sac',controller,script=script)
    controller.env=env
    env.probe_ticks=tuple(e['tick'] for e in task['events'])
    env.conditional_selector=lambda x,d:4 if d[0,24]>.5 else 0
    env.reset(options=dict(case_seed=case['seed'],dynamic_seed=case['dynamic_seed']))
    assert env.hidden_exists == case['target_present']
    assert sha(task['source_trace']) == task['source_trace_sha256']
    snapshots,reference,events = {},[],{}
    started=time.perf_counter()
    actual,reused,validated,paths = 0,0,0,[]
    try:
        # Capture BEFORE transition. The lawful-history append and schedule
        # hook must never be run twice on the same snapshot.
        while True:
            if env.tick in env.probe_ticks:
                snapshots[env.tick]=clone(env)
            _,_,done,truncated,_=env.transition()
            reference.append(env.last_record)
            event=env.last_record['timing']['decision_consequence']
            if event is not None:
                events[event['tick']]=event
            if done or truncated:
                break
        source=raw_trace(dict(trace=task['source_trace']))
        source_error=error(reference,source)
        assert source_error == 0.,source_error
        reference_path,reference_sha=write_trace(root/'reference.jsonl.gz',reference)
        for specification in task['events']:
            tick,phase=specification['tick'],specification['phase']
            snapshot,event=snapshots[tick],events[tick]
            assert event['phase']==phase
            assert [o['kind'] for o in event['options']]==specification['candidate_kinds']
            assert event['static_index']==specification['static_index']
            assert len(event['x'])==STATE_DIM
            assert np.asarray(event['descriptors']).shape==(len(event['options']),DESCRIPTOR_DIM)
            h=definition['parameters']['moving_prefix_ticks']
            futures=[]
            n=definition['future_draws_when_present'] if env.hidden_exists else definition['future_draws_when_absent']
            for future in range(n):
                future_seed=definition['future_seed']+101*case['seed']+17*tick+future
                outcomes=[]
                for a,option in enumerate(event['options']):
                    reuse = future==0 and a==event['static_index']
                    if reuse:
                        records=reference[tick:]
                        result=labels(env,records,h)
                        result.update(trace=reference_path,trace_sha256=reference_sha,trace_start=tick,
                            reused_source_suffix=True,force_consumed=False)
                        reused += len(records)
                        if validate_default:
                            branch=clone(snapshot)
                            branch.force_decision=(tick,phase,a)
                            branch.probe_ticks=(tick,)
                            repeated=run(branch)
                            assert branch.force_consumed and error(repeated,records)==0.
                            same_event(event,repeated[0]['timing']['decision_consequence'])
                            validated += len(repeated)
                            branch.close()
                    else:
                        branch=clone(snapshot)
                        branch.force_decision=(tick,phase,a)
                        branch.probe_ticks=(tick,)
                        if future:
                            branch.truth_rng=np.random.default_rng(future_seed)
                        assert np.array_equal(branch.target,snapshot.target)
                        try:
                            records=run(branch)
                            assert branch.force_consumed
                            same_event(event,records[0]['timing']['decision_consequence'])
                            result=labels(branch,records,h)
                            path,digest=write_trace(root/f't{tick}_{phase}_f{future}_a{a}.jsonl.gz',records)
                            result.update(trace=path,trace_sha256=digest,trace_start=0,
                                reused_source_suffix=False,force_consumed=True)
                            actual += len(records)
                        finally:
                            branch.close()
                    assert result['first_input']==reference[tick]['physical_input']
                    assert result['first_state_after']==reference[tick]['state_after']
                    result.update(candidate_index=a,kind=option['kind'],first=option['first'],suffix=option['suffix'])
                    outcomes.append(result)
                original=outcomes[event['original_index']]
                for result in outcomes:
                    result['delta_utility_vs_original']=result['utility']-original['utility']
                futures.append(dict(index=future,future_seed=None if not future else future_seed,outcomes=outcomes))
            group=dict(case_id=case['id'],map_group=case['map_group'],data_split=case['data_split'],
                target_present=case['target_present'],geometry_sha256=case['geometry_sha256'],profile=profile,
                tick=tick,phase=phase,event=event,futures=futures,
                immediate_prefix_labels=[o['check']['valid'] for o in event['options']],
                full_window_labels=[len(o['controls'])-1>=env.safety.steps and o['check']['valid'] for o in event['options']],
                same_current_hidden_state=True,features_identical_across_futures_and_choices=True,
                first_committed_interval_preserved=True,force_one_decision_only=True,
                hidden_truth_labels_only=True,independent_test=False,persistent_certified=False)
            path=root/f'group_{tick}_{phase}.json'
            save(path,group)
            paths.append(path.as_posix())
            snapshot.close()
        result=dict(case_id=case['id'],map_group=case['map_group'],data_split=case['data_split'],profile=profile,
            groups=len(paths),group_paths=paths,reference_intervals=len(reference),
            actual_branch_intervals=actual,reused_suffix_intervals=reused,
            default_validation_intervals=validated,source_physical_error=source_error,
            wall_s=time.perf_counter()-started,latency_script=script_path.as_posix(),latency_sha256=sha(script_path))
        save(root/'completed.json',result)
        return result
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_decision_consequence_20261109.json')
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--job-indices',type=int,nargs='+')
    parser.add_argument('--validate-default',action='store_true')
    args=parser.parse_args()
    cfg=read(args.config)
    assert cfg['local_gpu_only'] and not cfg['remote_allowed'] and not cfg['independent_test']
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    assert all(sha(path)==digest for path,digest in cfg['source_sha256'].items())
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    indices=args.job_indices if args.job_indices is not None else list(range(len(cfg['jobs'])))
    save(root/'definition.json',dict(config=args.config,config_sha256=sha(args.config),indices=indices,
        source_sha256=cfg['source_sha256'],started_at=datetime.now(timezone.utc).isoformat(),
        validate_default=args.validate_default,independent_test=False,new_actor_updates=0))
    spawn=multiprocessing.get_context('spawn')
    rows=[]
    started=time.perf_counter()
    save(root/'status.json',dict(state='running',completed=0,expected=len(indices)))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=spawn,
            initializer=warm_worker,initargs=(spawn.Lock(),str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,cfg['jobs'][i],cfg,str(root),args.validate_default) for i in indices]):
            row=future.result()
            rows.append(row)
            status=dict(state='running',completed=len(rows),expected=len(indices),
                groups=sum(r['groups'] for r in rows),
                physical_intervals=sum(r['reference_intervals']+r['actual_branch_intervals']+r['default_validation_intervals'] for r in rows),
                elapsed_s=time.perf_counter()-started)
            save(root/'status.json',status)
            print(dict(status,latest_case=row['case_id']),flush=True)
    csv_write(root/'jobs.csv',rows)
    result=dict(status,state='completed',wall_s=time.perf_counter()-started,
        source_maximum_physical_error=max(r['source_physical_error'] for r in rows),
        reused_suffix_intervals=sum(r['reused_suffix_intervals'] for r in rows),
        branch_intervals=sum(r['actual_branch_intervals'] for r in rows),
        reference_intervals=sum(r['reference_intervals'] for r in rows),
        default_validation_intervals=sum(r['default_validation_intervals'] for r in rows),
        new_actor_updates=0,new_sac_training_steps=0,new_gpu_optimizer_updates=0,
        local_gpu_only=True,remote_connections=0,independent_test=False,persistent_certified=False)
    save(root/'completed.json',result)
    save(root/'status.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    main()
