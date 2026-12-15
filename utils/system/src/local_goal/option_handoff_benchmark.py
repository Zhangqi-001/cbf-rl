"""Frozen full-start comparison with the original physical control executor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, setup, csv_write
from .intervention import InterventionEnv
from .option_handoff import HandoffSelector, load
from .queue_application_check import verify_application
from .route_option_analysis import raw_trace
from .expanded_intervention_benchmark import warm_worker


def episode(case, cohort, profile, method, cfg, models, folder):
    target = Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json'
    if cfg.get('_resume') and target.exists():
        previous = read(target)
        assert previous['method'] == method and previous['case_id'] == case['id'] and previous['profile'] == profile
        assert sha(previous['trace']) == previous['trace_sha256']
        return previous
    setup(True)
    selector = None
    if method != 'base_sac':
        spec = models['coupled']
        assert sha(spec['path']) == spec['sha256']
        selector = HandoffSelector(cfg, None if method == 'task_greedy' else load(spec['path']), method)

    class ConfiguredEnv(InterventionEnv):
        parameters = cfg['parameters']

        def __init__(self, *args, **kwargs):
            super().__init__(*args, selector=selector, **kwargs)

    from . import benchmark
    benchmark.LocalEnv = ConfiguredEnv
    base = read(cfg['base_config'])
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, base, exact_cache=True)
    records = raw_trace(row)
    choices = [r['timing']['intervention_choice'] for r in records
               if r['timing']['intervention_choice'] is not None]
    selected = [c for c in choices if c['candidate'] >= 0]
    assert len(selected) <= 1
    for r in records:
        t, p = r['timing'], r['timing']['task_prefix']
        if p['used']:
            assert p['valid'] and p['strict_rest'] and p['full'] >= -1e-6
            assert not t['planner_accepted'] and not t['executor_deadline_miss']
            assert np.max(abs(np.asarray(p['next_input'])-t['scheduled_action'])) < 1e-8
    application = verify_application(records, base)
    durations = [r['timing']['measured_complete_chain_wall_ms'] for r in records]
    eligible = [c['selection_ms'] for c in choices if c['scores'] is not None]
    row.update(method=method, cohort=cohort,
        source_row=(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
        interventions_selected=len(selected), selected_tick=selected[0]['tick'] if selected else None,
        selected_candidate=selected[0]['candidate'] if selected else None,
        selected_mode=selected[0]['name'] if selected else None,
        selected_execute_ticks=selected[0]['execute_ticks'] if selected else 0,
        forced_schedule_steps=sum(r['timing']['task_prefix']['used'] for r in records),
        application_check=application,
        tv_per_distance=row['tv']/max(row['travelled_m'], 1e-9),
        sync_compute_p95_ms=float(np.percentile(durations, 95)),
        sync_compute_p99_ms=float(np.percentile(durations, 99)),
        eligible_selection_p95_ms=float(np.percentile(eligible, 95)) if eligible else None,
        independent_test=False, online_hidden_truth_used=False, persistent_certified=False,
        scope='full_start_development_same_exogenous_service_clock', physical_run=True,
        complete_async_timing_revalidated=False, trace_sha256=sha(row['trace']))
    save(row['source_row'], row)
    return row


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True)
    p.add_argument('--models', required=True); p.add_argument('--output', required=True)
    p.add_argument('--methods', nargs='+'); p.add_argument('--cohort', choices=['key', 'fresh', 'both'], default='both')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(); cfg = read(args.config); models = read(args.models)
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    methods = args.methods or cfg['evaluation_methods']
    assert set(methods) <= set(cfg['evaluation_methods'])
    cfg['_resume'] = args.resume
    out = Path(args.output); out.mkdir(parents=True, exist_ok=args.resume)
    definition_name = 'resume_definition.json' if args.resume else 'definition.json'
    save(out/definition_name, dict(config=args.config, config_sha256=sha(args.config),
        models=models, model_manifest=args.models, model_manifest_sha256=sha(args.models), methods=methods,
        independent_test=False, actor_updates=0,
        source_sha256={p: sha(p) for p in ['src/local_goal/option_handoff.py',
            'src/local_goal/option_handoff_benchmark.py', 'src/local_goal/intervention.py']}))
    tasks = []
    for cohort in ['key', 'fresh'] if args.cohort == 'both' else [args.cohort]:
        cases = cfg['key_cases'] if cohort == 'key' else cfg['evaluation_cases']
        for method in methods:
            for profile in cfg['evaluation_profiles']:
                folder = out/cohort/method/profile
                for sub in ['rows', 'traces', 'events']:
                    (folder/sub).mkdir(parents=True, exist_ok=True)
                tasks.extend((case, cohort, profile, method, cfg, models, str(folder)) for case in cases)
    rows = []; start = time.perf_counter()
    os.environ['OMP_NUM_THREADS'] = '1'
    spawn = multiprocessing.get_context('spawn'); lock = spawn.Lock()
    save(out/'status.json', dict(state='running', completed=0, expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
         initializer=warm_worker, initargs=(lock, str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(episode, *t) for t in tasks]):
            row = future.result(); rows.append(row)
            print({k: row[k] for k in ['case_id', 'cohort', 'profile', 'method', 'success',
                  'geometric_contact', 'timeout', 'interventions_selected', 'selected_mode']}, flush=True)
            save(out/'status.json', dict(state='running', completed=len(rows), expected=len(tasks),
                physical_intervals=sum(r['steps'] for r in rows)))
    csv_write(out/'summary.csv', rows)
    result = dict(state='completed', episodes=len(rows), physical_intervals=sum(r['steps'] for r in rows),
                  wall_s=time.perf_counter()-start, actor_updates=0, independent_test=False)
    save(out/'completed.json', result); save(out/'status.json', result); print(result, flush=True)


if __name__ == '__main__':
    main()
