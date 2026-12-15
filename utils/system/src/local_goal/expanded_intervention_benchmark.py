"""Sparse, single-intervention evaluation with an unchanged physical executor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import multiprocessing
import os
import shutil
import time

import numpy as np

from .common import read, save, sha, setup, csv_write
from .intervention import InterventionEnv
from .expanded_intervention_model import load
from .sequential_intervention import SequentialSelector, load_wait
from .route_option_analysis import raw_trace


def warm_worker(lock, startup_log):
    # Startup is outside episode timings; open Windows CUDA contexts in order.
    with lock:
        setup(True)
        import torch
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.1)
        torch.zeros(1,device='cuda').add_(1)
        torch.cuda.synchronize()
        with open(startup_log,'a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(pid=os.getpid(),cuda_initialized=True))+'\n')


def episode(case, cohort, profile, method, cfg, models, folder):
    setup(True)
    selector = None
    spec = models.get(method, {})
    if method != 'base_sac':
        for label in ['effect', 'wait']:
            if label in spec:
                assert sha(spec[label]['path']) == spec[label]['sha256']
        effect = load(spec['effect']['path'])
        wait = load_wait(spec['wait']['path']) if 'wait' in spec else None
        selector = SequentialSelector(cfg, spec['selector_mode'], wait, effect)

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
    assert all(c['tick'] in cfg['probe_ticks'] for c in selected)
    assert all(len(c['attempts']) <= cfg['maximum_candidate_checks'] for c in choices)
    used = 0
    for r in records:
        t, p = r['timing'], r['timing']['task_prefix']
        if p['used']:
            assert p['valid'] and p['full'] >= -1e-6 and p['strict_rest']
            assert not t['planner_accepted'] and not t['executor_deadline_miss']
            assert np.max(abs(np.asarray(p['next_input']) - t['scheduled_action'])) < 1e-8
            used += 1
    schedule_error = max((float(np.max(abs(np.asarray(a['timing']['scheduled_action']) - b['physical_input'])))
                          for a, b in zip(records, records[1:])), default=0.)
    assert schedule_error < 1e-7
    eligible = [c for c in choices if c['scores'] is not None]
    durations = [r['timing']['measured_complete_chain_wall_ms'] for r in records]
    row.update(method=method, cohort=cohort,
               source_row=(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
               selector_spec=spec, intervention_decisions=len(choices),
               eligible_decisions=len(eligible), interventions_selected=len(selected),
               selected_tick=selected[0]['tick'] if selected else None,
               selected_candidate=selected[0]['candidate'] if selected else None,
               forced_schedule_steps=used,
               selected_suffix_checks=sum(len(c['attempts']) for c in choices),
               selected_nonfinite_steps=sum(not r['timing']['selected_finite'] for r in records),
               schedule_application_error=schedule_error,
               tv_per_distance=row['tv']/max(row['travelled_m'], 1e-9),
               sync_compute_p95_ms=float(np.percentile(durations, 95)),
               sync_compute_p99_ms=float(np.percentile(durations, 99)),
               eligible_selection_p95_ms=float(np.percentile([c['selection_ms'] for c in eligible], 95)) if eligible else None,
               independent_test=False, online_hidden_truth_used=False, persistent_certified=False,
               scope='fixed_new_map_development_sparse_intervention', physical_run=True,
               trace_sha256=sha(row['trace']))
    save(row['source_row'], row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_intervention_expanded_evaluation_20261108.json')
    parser.add_argument('--models', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cfg, models = read(args.config), read(args.models)
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    assert sha(cfg['data_config']) == cfg['data_config_sha256']
    methods = args.methods or cfg['evaluation_methods']
    assert set(methods) <= set(cfg['evaluation_methods'])
    assert all(m == 'base_sac' or m in models for m in methods)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    sources = ['src/local_goal/expanded_intervention_benchmark.py',
               'src/local_goal/sequential_intervention.py', 'src/local_goal/intervention.py',
               'src/local_goal/intervention_value.py', 'src/local_goal/benchmark.py']
    sources.append('src/local_goal/expanded_intervention_model.py')
    for p in sources:
        shutil.copy2(p, out/Path(p).name)
    save(out/'definition.json', dict(config_sha256=sha(args.config), models=models, methods=methods,
         source_sha256={p: sha(p) for p in sources}, actor_updates=0, independent_test=False))
    tasks = []
    for cohort, cases in [('key', cfg['key_cases']), ('fresh', cfg['evaluation_cases'])]:
        for method in methods:
            for profile in cfg['evaluation_profiles']:
                folder = out/cohort/method/profile
                for sub in ['rows', 'traces', 'events']:
                    (folder/sub).mkdir(parents=True, exist_ok=True)
                tasks.extend((case, cohort, profile, method, cfg, models, str(folder)) for case in cases)
    results = []
    save(out/'status.json', dict(state='running', completed=0, expected=len(tasks)))
    started = time.perf_counter()
    os.environ['OMP_NUM_THREADS']='1'
    spawn=multiprocessing.get_context('spawn')
    lock=spawn.Lock()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=spawn,
         initializer=warm_worker,initargs=(lock,str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(episode, *t) for t in tasks]):
            row = future.result()
            results.append(row)
            print({k: row[k] for k in ['case_id', 'cohort', 'profile', 'method', 'success',
                   'geometric_contact', 'timeout', 'interventions_selected', 'forced_schedule_steps']}, flush=True)
            save(out/'status.json', dict(state='running', completed=len(results), expected=len(tasks)))
    csv_write(out/'summary.csv', results)
    save(out/'completed.json', dict(episodes=len(results), physical_intervals=sum(r['steps'] for r in results),
         wall_s=time.perf_counter()-started, actor_updates=0, independent_test=False))
    save(out/'status.json', dict(state='completed', completed=len(results), expected=len(tasks)))


if __name__ == '__main__':
    main()
