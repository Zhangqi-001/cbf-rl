"""Actual paired completions of revalidated finite-prefix interventions."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import gzip
import json
import shutil
import time

import numpy as np

from .common import read,save,sha,setup,load_base,features
from .exact_cache import install
from .branch_contact import classify
from .task_recourse import PrefixBranchEnv,FrozenController,alternatives,candidate_subset
from .route_option_analysis import raw_trace
from src.stage4b.evaluate import script_for


def clone(env):
    shared=[env.callback.model,env.cfg,env.map,env.graph,env.navigator,env.delay_script]
    result=copy.deepcopy(env,{id(x):x for x in shared})
    result.callback.env=result
    assert result.planner.owner is result and result.planner.callback is result.callback
    return result


def continuation(env):
    records=[]
    while True:
        _,_,done,timeout,_=env.transition()
        records.append(env.last_record)
        if done or timeout:
            break
    geometry=classify(env,records)
    return dict(success=bool(records[-1]['success']),contact=geometry['geometric_contact'],
        timeout=bool(records[-1]['timeout']),collision_flag=bool(records[-1]['collision']),
        collision_class=geometry['collision_class'],remaining_intervals=len(records),
        final_goal_distance=float(np.linalg.norm(env.goal-env.ego[:2])),
        waiting_s=env.cfg['dt']*sum(r['state'][3]<.1 for r in records),
        force_used_intervals=sum(r['timing']['task_prefix']['used'] for r in records),
        task_utility=float(records[-1]['success'])-float(geometry['geometric_contact'])
            -.1*float(records[-1]['timeout'])-.001*len(records),
        terminal_state=env.ego.tolist(),first_input=records[0]['physical_input'],
        first_state_after=records[0]['state_after'],offline_truth_labels_only=True),records


def job(definition,index,output):
    setup(True)
    import torch
    torch.set_num_threads(1)
    install()
    cfg=read(definition['base_config'])
    decl=read(definition['prior_declaration'])
    task=definition['jobs'][index]
    case=next(c for c in decl['key_cases']+decl['fresh_cases'] if c['id']==task['case_id'])
    expected=raw_trace(read(task['source_row']))
    script,_=script_for(cfg,case,task['profile'])
    controller=FrozenController(load_base('cuda'))
    PrefixBranchEnv.parameters=decl['parameters']
    env=PrefixBranchEnv(cfg,'frozen_sac',controller,script=script)
    controller.env=env
    options=dict(case_seed=case['seed'])
    if 'dynamic_seed' in case:
        options['dynamic_seed']=case['dynamic_seed']
    env.reset(options=options)
    replay_error=0.
    started=time.perf_counter()
    try:
        while env.tick<task['tick']:
            tick=env.tick
            env.transition()
            for field in ['state','state_after','physical_input']:
                replay_error=max(replay_error,float(np.max(abs(np.asarray(env.last_record[field])-expected[tick][field]))))
        assert replay_error<1e-10
        tick=env.tick
        current=env.scheduled['control'].copy() if env.scheduled is not None else env.current.copy()
        # Build on a disposable clone so route/lookout cache preparation
        # cannot alter the no-op reference environment.
        probe=clone(env)
        choices=alternatives(probe.safety,probe.ego,current,probe.belief,decl['parameters'])
        choices=candidate_subset(choices)
        probe.close()
        output=Path(output)
        folder=output/f'job_{index:02d}'
        folder.mkdir(exist_ok=True)
        results=[]
        for i,candidate in enumerate([None]+choices):
            b=clone(env)
            if candidate is not None:
                b.set_branch(candidate['plan'],definition['prefix_ticks'])
            result,records=continuation(b)
            if i==0:
                target=expected[tick:]
                assert len(records)==len(target)
                noop_error=max(float(np.max(abs(np.asarray(a[field])-z[field])))
                    for a,z in zip(records,target) for field in ['state','state_after','physical_input'])
                assert noop_error<1e-10
                result['noop_complete_error']=noop_error
            descriptor=({k:v for k,v in candidate.items() if k!='plan'} if candidate else None)
            result.update(case_id=case['id'],profile=task['profile'],probe_tick=tick,
                branch=i,name=candidate['name'] if candidate else 'no_op',descriptor=descriptor,
                map_group=case.get('map_group',case.get('layout',case['seed']//2)),
                source_row=task['source_row'],source_row_sha256=sha(task['source_row']),
                replay_error=replay_error)
            trace=folder/f'branch_{i:02d}.jsonl.gz'
            with gzip.open(trace,'wt',encoding='utf-8',compresslevel=3) as f:
                for r in records:
                    f.write(json.dumps(r,separators=(',',':'),default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
            result.update(trace=trace.as_posix(),trace_sha256=sha(trace))
            results.append(result)
            b.close()
            save(folder/f'branch_{i:02d}.json',result)
            print(json.dumps(dict(job=index,case=case['id'],tick=tick,branch=result['name'],
                success=result['success'],contact=result['contact'],timeout=result['timeout'],
                physical_intervals=result['remaining_intervals'],used=result['force_used_intervals'])),flush=True)
        assert all(np.max(abs(np.asarray(r['first_input'])-results[0]['first_input']))<1e-10 for r in results)
        assert all(np.max(abs(np.asarray(r['first_state_after'])-results[0]['first_state_after']))<1e-10 for r in results)
        save(folder/'group.json',results)
        return dict(job=index,case=case['id'],tick=tick,branches=len(results),
            replayed_prefix_intervals=tick,branch_intervals=sum(r['remaining_intervals'] for r in results),
            noop_complete_error=results[0]['noop_complete_error'],replay_error=replay_error,
            success_choices=[r['name'] for r in results if r['success']],wall_s=time.perf_counter()-started)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/local_task_recourse_20261108.json')
    p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--job-indices',nargs='+',type=int)
    args=p.parse_args()
    d=read(args.config)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    files=[Path('src/local_goal/task_recourse.py'),Path(__file__)]
    save(out/'definition.json',dict(config=d,config_sha256=sha(args.config),
        source_sha256={p.as_posix():sha(p) for p in files},independent_test=False))
    for file in files:
        shutil.copy2(file,out/file.name)
    indices=args.job_indices or list(range(len(d['jobs'])))
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,d,i,str(out)) for i in indices]
        for f in as_completed(futures):
            r=f.result()
            results.append(r)
            save(out/'status.json',dict(completed=len(results),expected=len(indices),results=results))
    save(out/'completed.json',dict(jobs=len(results),branches=sum(r['branches'] for r in results),
        branch_intervals=sum(r['branch_intervals'] for r in results),
        replay_prefix_intervals=sum(r['replayed_prefix_intervals'] for r in results),
        maximum_noop_error=max(r['noop_complete_error'] for r in results),
        maximum_replay_error=max(r['replay_error'] for r in results),
        new_full_start_evaluation_episodes=0,policy_updates=0,results=results))
    print(read(out/'completed.json'),flush=True)


if __name__=='__main__':
    main()
