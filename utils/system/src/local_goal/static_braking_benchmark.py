"""Actual guard episodes with immutable matched baseline references."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, csv_write
from .static_braking_guard import StaticBrakingGuardEnv
from .route_option_analysis import raw_trace
from .queue_application_check import verify_application
from .expanded_intervention_benchmark import warm_worker


def episode(case, cohort, profile, config, folder):
    from . import benchmark
    benchmark.LocalEnv = StaticBrakingGuardEnv
    cfg = read(config)
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, read(cfg['base_config']), exact_cache=True)
    records = raw_trace(row)
    changes = [r for r in records if r['timing']['static_braking_guard']['changed']]
    for r in changes:
        status = r['timing']['static_braking_guard']
        assert status['brake_static'] >= -1e-6 and status['brake_strict_rest']
        assert status['brake_full'] < -1e-6
        assert not r['timing']['selected_finite'] or r['timing']['planner_accepted']
    check = verify_application(records, read(cfg['base_config']))
    row.update(method='static_guard', cohort=cohort, source_row=(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
        application_check=check, guard_changes=len(changes),
        guard_scheduled=sum(r['timing']['static_braking_guard']['scheduled_guard'] for r in records),
        guard_first_change_s=changes[0]['t'] if changes else None,
        tv_per_distance=row['tv']/max(row['travelled_m'], 1e-9),
        independent_test=False, online_hidden_truth_used=False, persistent_certified=False,
        physical_run=True, complete_async_timing_revalidated=False, trace_sha256=sha(row['trace']))
    save(row['source_row'], row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--phase', choices=['targeted', 'remaining'], required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    cfg, root = read(args.config), Path(args.root)
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    out = root/'evaluation_v1'
    out.mkdir(exist_ok=args.phase == 'remaining')
    targets = {(r['case_id'], r['profile']) for r in cfg['targeted_failures']}
    tasks = []
    for cohort, cases in [('fresh', cfg['evaluation_cases']), ('prior_development', cfg['regression_cases']),
        ('key', cfg['key_cases'])]:
        for profile in cfg['evaluation_profiles']:
            folder = out/cohort/'static_guard'/profile
            for sub in ['rows', 'traces', 'events']:
                (folder/sub).mkdir(parents=True, exist_ok=True)
            for case in cases:
                targeted = (case['id'], profile) in targets
                if targeted == (args.phase == 'targeted'):
                    tasks.append((case, cohort, profile, args.config, str(folder)))
    save(out/(args.phase+'_definition.json'), dict(config=args.config, config_sha256=sha(args.config),
        source_sha256={p: sha(p) for p in [__file__, 'src/local_goal/static_braking_guard.py',
            'src/stage3e/execution.py', 'src/stage4a_verification/controlled_clock.py']},
        episodes=len(tasks), phase=args.phase, independent_test=False,
        only_original_seventh_branch=True, vehicle_and_safety_parameters_changed=False))
    spawn = multiprocessing.get_context('spawn')
    lock = spawn.Lock()
    results = []
    started = time.perf_counter()
    save(out/(args.phase+'_status.json'), dict(state='running', completed=0, expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn, initializer=warm_worker,
        initargs=(lock, str(out/(args.phase+'_worker_startup.jsonl')))) as pool:
        for f in as_completed([pool.submit(episode, *task) for task in tasks]):
            row = f.result()
            results.append(row)
            print({k: row[k] for k in ['case_id', 'profile', 'success', 'geometric_contact', 'timeout',
                'guard_changes', 'guard_first_change_s']}, flush=True)
            save(out/(args.phase+'_status.json'), dict(state='running', completed=len(results),
                expected=len(tasks), physical_intervals=sum(r['steps'] for r in results)))
    summary = dict(state='completed', phase=args.phase, episodes=len(results),
        physical_intervals=sum(r['steps'] for r in results), wall_s=time.perf_counter()-started,
        actor_updates=0, independent_test=False)
    save(out/(args.phase+'_completed.json'), summary)
    save(out/(args.phase+'_status.json'), summary)
    if args.phase == 'remaining':
        rows = [read(p) for p in out.glob('*/*/*/rows/*.json')]
        assert len(rows) == 128
        csv_write(out/'summary.csv', rows)
        save(out/'completed.json', dict(state='completed', episodes=len(rows),
            physical_intervals=sum(r['steps'] for r in rows), actor_updates=0, independent_test=False))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
