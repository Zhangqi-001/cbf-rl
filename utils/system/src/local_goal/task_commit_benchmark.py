"""Full-start development comparison of prefix execution and task ranking."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import shutil
import json
import time

import numpy as np

from .common import read,save,sha,setup,csv_write
from .route_option_analysis import raw_trace
from .plan_retention_benchmark import summarize
from .task_commit import TaskCommitEnv


def episode(case,mode,profile,output,cfg,definition):
    from . import benchmark
    benchmark.LocalEnv=TaskCommitEnv
    TaskCommitEnv.mechanism=mode
    TaskCommitEnv.parameters=definition['parameters']
    row=benchmark.episode(case,'frozen_sac',None,profile,output,cfg,exact_cache=True)
    row.update(mechanism=mode,independent_test=False,online_hidden_truth_used=False,
               scope='finite_prefix_execution_and_terminal_ranking_development',historical_reference=False)
    summarize(row)
    records=raw_trace(row)
    durations=[r['timing']['measured_complete_chain_wall_ms'] for r in records]
    forced=[r['timing']['task_prefix'] for r in records]
    selects=[r['timing']['task_selection'] for r in records if r['timing']['task_selection']]
    row.update(task_selection_steps=len(selects),task_prefix_used_steps=sum(r['used'] for r in forced),
        task_prefix_invalid_steps=sum(r.get('requested',False) and not r.get('valid',False) for r in forced),
        task_prefix_planner_rejections=sum(r['timing'].get('switch_recheck',{}).get('task_prefix_gate',False) for r in records),
        task_choice_families={name:sum(s['selected']==name for s in selects) for name in sorted({s['selected'] for s in selects})},
        measured_sync_chain_p95_ms=float(np.percentile(durations,95)),
        measured_sync_chain_p99_ms=float(np.percentile(durations,99)),
        minimum_forced_remainder_margin=min((r['full'] for r in forced if r['used']),default=None))
    save(Path(output)/'rows'/f'{case["id"]}_frozen_sac.json',row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/local_task_commit_20261108.json')
    p.add_argument('--cohort',choices=['key','fresh'],default='key')
    p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    setup(True)
    d=read(args.config)
    cfg=read(d['base_config'])
    cases=d[args.cohort+'_cases']
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    sources=[p for mod in ['local_goal','stage2','stage2b','stage3a','stage3b','stage3c','stage3d','stage3e','stage4a','stage4b','stage4a_verification','unstructured_v1']
             for p in (Path('src')/mod).iterdir() if p.is_file() and p.suffix in ['.py','.c','.so']]
    save(out/'definition.json',dict(cohort=args.cohort,config_sha256=sha(args.config),
        checkpoint_sha256=sha(cfg['stage3c_checkpoint']),cases=cases,mechanisms=d['mechanisms'],
        profiles=d['profiles'],policy_updates=0,source_sha256={p.as_posix():sha(p) for p in sources}))
    for p in sources:
        dest=out/'implementation_source'/p
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
    tasks=[]
    for mode in d['mechanisms']:
        for profile in d['profiles']:
            folder=out/mode/profile
            for sub in ['rows','traces','events']:
                (folder/sub).mkdir(parents=True,exist_ok=True)
            for case in cases:
                tasks.append((case,mode,profile,str(folder),cfg,d))
    results=[]
    start=time.perf_counter()
    save(out/'status.json',dict(state='running',completed=0,expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(episode,*t) for t in tasks]):
            row=f.result()
            results.append(row)
            print(json.dumps({k:row[k] for k in ['case_id','mechanism','profile','success','geometric_contact','timeout','steps','task_prefix_used_steps']},ensure_ascii=False),flush=True)
            save(out/'status.json',dict(state='running',completed=len(results),expected=len(tasks)))
    csv_write(out/'summary.csv',results)
    save(out/'completed.json',dict(new_full_start_episodes=len(results),physical_intervals=sum(r['steps'] for r in results),
        wall_s=time.perf_counter()-start,policy_updates=0,independent_test=False))
    save(out/'status.json',dict(state='completed',completed=len(results),expected=len(tasks)))


if __name__=='__main__':
    main()
