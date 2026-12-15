"""Paired original-library remainder correction, with explicit reused rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

from .common import read, save, sha, csv_write
from .original_backup_remainder import OriginalBackupRemainderEnv
from .route_option_analysis import raw_trace
from .queue_application_check import verify_application
from .expanded_intervention_benchmark import warm_worker


def episode(case, cohort, profile, definition, folder):
    from . import benchmark
    benchmark.LocalEnv = OriginalBackupRemainderEnv
    cfg = read(definition['base_config'])
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, cfg, exact_cache=True)
    records = raw_trace(row)
    uses = [r for r in records if r['timing']['original_backup_remainder']['scheduled']]
    for r in uses:
        status = r['timing']['original_backup_remainder']
        assert not r['timing']['selected_finite']
        assert status['check']['valid'] and status['check']['end_tick'] > round(r['t']/cfg['dt'])
        assert not r['timing']['planner_accepted'] and not r['timing']['executor_deadline_miss']
    check = verify_application(records, cfg)
    row.update(method='original_remainder', cohort=cohort,
        source_row=(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
        application_check=check, remainder_scheduled=len(uses),
        remainder_first_s=uses[0]['t'] if uses else None,
        tv_per_distance=row['tv']/max(row['travelled_m'],1e-9),
        independent_test=False, online_hidden_truth_used=False, persistent_certified=False,
        physical_run=True, complete_async_timing_revalidated=False, trace_sha256=sha(row['trace']))
    save(row['source_row'],row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--phase',choices=['targeted','remaining'],required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    definition,root=read(args.config),Path(args.output)
    assert sha(definition['base_config']) == definition['base_config_sha256']
    root.mkdir(parents=True,exist_ok=args.phase=='remaining')
    targets={(r['case_id'],r['profile']) for r in definition['targeted_cases']}
    tasks=[]
    for cohort,key in [('fresh','evaluation_cases'),('prior_development','regression_cases'),('key','key_cases')]:
        for profile in definition['evaluation_profiles']:
            folder=root/cohort/'original_remainder'/profile
            for sub in ['rows','traces','events']:
                (folder/sub).mkdir(parents=True,exist_ok=True)
            for case in definition[key]:
                if ((case['id'],profile) in targets)==(args.phase=='targeted'):
                    tasks.append((case,cohort,profile,definition,str(folder)))
    save(root/(args.phase+'_declaration.json'),dict(config=args.config,config_sha256=sha(args.config),
        source_sha256={p:sha(p) for p in [__file__,'src/local_goal/original_backup_remainder.py',
            'src/local_goal/static_braking_guard.py','src/stage3e/execution.py',
            'src/stage4a_verification/controlled_clock.py']},episodes=len(tasks),
        new_training_updates=0,independent_test=False))
    results=[]
    context=multiprocessing.get_context('spawn')
    lock=context.Lock()
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context,initializer=warm_worker,
        initargs=(lock,str(root/(args.phase+'_worker_startup.jsonl')))) as pool:
        for future in as_completed([pool.submit(episode,*t) for t in tasks]):
            row=future.result()
            results.append(row)
            print({k:row[k] for k in ['case_id','profile','success','geometric_contact','timeout',
                'remainder_scheduled','remainder_first_s']},flush=True)
            save(root/(args.phase+'_status.json'),dict(state='running',completed=len(results),
                expected=len(tasks),physical_intervals=sum(r['steps'] for r in results)))
    result=dict(state='completed',episodes=len(results),physical_intervals=sum(r['steps'] for r in results),
        wall_s=time.perf_counter()-began,new_training_updates=0,independent_test=False)
    save(root/(args.phase+'_completed.json'),result)
    save(root/(args.phase+'_status.json'),result)
    if args.phase=='remaining':
        rows=[read(p) for p in root.glob('*/*/*/rows/*.json')]
        assert len(rows)==128
        csv_write(root/'summary.csv',rows)
        save(root/'completed.json',dict(state='completed',episodes=len(rows),
            physical_intervals=sum(r['steps'] for r in rows),new_training_updates=0,independent_test=False))
    print(result,flush=True)


if __name__=='__main__':
    main()
