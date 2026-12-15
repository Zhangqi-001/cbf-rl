"""Full-start, paired common-delay comparison after freezing all predictors."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import multiprocessing
import os
import shutil
import time

import numpy as np

from .common import read, save, sha, setup, csv_write
from .intervention import InterventionEnv
from .multifuture_recourse import JointSelector, load
from .route_option_analysis import raw_trace
from .expanded_intervention_benchmark import warm_worker


def episode(case, cohort, profile, method, cfg, models, folder):
    setup(True)
    selector = None
    if method == 'old_point':
        from .sequential_intervention import SequentialSelector
        from .expanded_intervention_model import load as load_old
        old_cfg = read('configs/local_intervention_expanded_wait_finite_20261108.json')
        spec = old_cfg['frozen_effect']
        assert sha(spec['path']) == spec['sha256']
        selector = SequentialSelector(old_cfg, 'point_sparse', effect_model=load_old(spec['path']))
    elif method != 'base_sac':
        spec = models['distribution' if method == 'mean_only' else method]
        assert sha(spec['path']) == spec['sha256']
        selector = JointSelector(cfg, load(spec['path']), mean_only=method == 'mean_only')

    class ConfiguredEnv(InterventionEnv):
        parameters = cfg['parameters']

        def __init__(self, *args, **kwargs):
            super().__init__(*args, selector=selector, **kwargs)

    from . import benchmark
    benchmark.LocalEnv = ConfiguredEnv
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, read(cfg['base_config']), exact_cache=True)
    records = raw_trace(row)
    choices = [r['timing']['intervention_choice'] for r in records if r['timing']['intervention_choice'] is not None]
    selected = [c for c in choices if c['candidate'] >= 0]
    assert len(selected) <= 1
    used = 0
    for r in records:
        t, p = r['timing'], r['timing']['task_prefix']
        if p['used']:
            assert p['valid'] and p['strict_rest'] and p['full'] >= -1e-6
            assert not t['planner_accepted'] and not t['executor_deadline_miss']
            assert np.max(abs(np.asarray(p['next_input'])-t['scheduled_action'])) < 1e-8
            used += 1
    schedule_error = max((float(np.max(abs(np.asarray(a['timing']['scheduled_action'])-b['physical_input'])))
                          for a, b in zip(records, records[1:])), default=0.)
    assert schedule_error < 1e-7
    eligible = [c for c in choices if c['scores'] is not None]
    durations = [r['timing']['measured_complete_chain_wall_ms'] for r in records]
    row.update(method=method, cohort=cohort, source_row=(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
        interventions_selected=len(selected), selected_tick=selected[0]['tick'] if selected else None,
        selected_candidate=selected[0]['candidate'] if selected else None, forced_schedule_steps=used,
        schedule_application_error=schedule_error, selected_nonfinite_steps=sum(not r['timing']['selected_finite'] for r in records),
        tv_per_distance=row['tv']/max(row['travelled_m'], 1e-9),
        sync_compute_p95_ms=float(np.percentile(durations, 95)), sync_compute_p99_ms=float(np.percentile(durations, 99)),
        eligible_selection_p95_ms=float(np.percentile([c['selection_ms'] for c in eligible], 95)) if eligible else None,
        independent_test=False, online_hidden_truth_used=False, persistent_certified=False,
        scope='new_map_development_single_optional_intervention', physical_run=True, trace_sha256=sha(row['trace']))
    save(row['source_row'], row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/local_multifuture_recourse_fit_20261108.json')
    p.add_argument('--models', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--methods', nargs='+')
    p.add_argument('--cohort', choices=['key', 'fresh', 'both'], default='both')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    cfg, models = read(args.config), read(args.models)
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    methods = args.methods or cfg['evaluation_methods']
    assert set(methods) <= set(cfg['evaluation_methods'])
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    sources = ['src/local_goal/multifuture_benchmark.py', 'src/local_goal/multifuture_recourse.py',
               'src/local_goal/intervention.py', 'src/local_goal/benchmark.py', 'src/local_goal/sequential_intervention.py']
    for path in sources:
        shutil.copy2(path, out/Path(path).name)
    save(out/'definition.json', dict(config=args.config, config_sha256=sha(args.config),
        model_manifest=args.models, model_manifest_sha256=sha(args.models), models=models, methods=methods,
        source_sha256={path: sha(path) for path in sources}, independent_test=False, actor_updates=0))
    tasks = []
    for cohort in ['key', 'fresh'] if args.cohort == 'both' else [args.cohort]:
        cases = cfg['key_cases'] if cohort == 'key' else cfg['evaluation_cases']
        for method in methods:
            for profile in cfg['evaluation_profiles']:
                folder = out/cohort/method/profile
                for sub in ['rows', 'traces', 'events']:
                    (folder/sub).mkdir(parents=True, exist_ok=True)
                tasks.extend((case, cohort, profile, method, cfg, models, str(folder)) for case in cases)
    rows = []
    started = time.perf_counter()
    os.environ['OMP_NUM_THREADS'] = '1'
    spawn = multiprocessing.get_context('spawn')
    lock = spawn.Lock()
    save(out/'status.json', dict(state='running', completed=0, expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
         initializer=warm_worker, initargs=(lock, str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(episode, *task) for task in tasks]):
            row = future.result(); rows.append(row)
            print({k: row[k] for k in ['case_id', 'cohort', 'profile', 'method', 'success',
                   'geometric_contact', 'timeout', 'interventions_selected']}, flush=True)
            save(out/'status.json', dict(state='running', completed=len(rows), expected=len(tasks),
                physical_intervals=sum(r['steps'] for r in rows)))
    csv_write(out/'summary.csv', rows)
    save(out/'completed.json', dict(episodes=len(rows), physical_intervals=sum(r['steps'] for r in rows),
        wall_s=time.perf_counter()-started, actor_updates=0, independent_test=False))
    save(out/'status.json', dict(state='completed', completed=len(rows), expected=len(tasks)))


if __name__ == '__main__':
    main()
