"""Reuse the frozen physical executor for the shared-baseline ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import sys
import time

from .common import read, save, sha, setup, csv_write
from .handoff_set_baseline import load
from .expanded_intervention_benchmark import warm_worker


def run_episode(case, cohort, profile, method, cfg, spec, folder):
    from . import option_handoff_benchmark as reference
    reference.load = load
    row = reference.episode(case, cohort, profile, method, cfg, {'coupled': spec}, folder)
    row['selector_checkpoint_sha256'] = None if spec is None else spec['sha256']
    row['shared_baseline_geometry'] = method == 'pooled'
    save(row['source_row'], row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--kind', choices=['contract', 'evaluate'], required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    root, out = Path(args.root), Path(args.output)
    cfg = read(args.config)
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    if args.kind == 'contract':
        from . import option_handoff_contract as original
        original.load = load
        sys.argv = [__file__, '--config', args.config, '--models', str(root/'models_v1/models.json'),
            '--output', args.output]
        original.main()
        return
    assert read(root/'information_contract/completed.json')['passed']
    new = read(root/'models_v1/models.json')['coupled']
    old = read('results/local_option_handoff_20261108/models_v1/models.json')['coupled']
    for spec in [old, new]:
        assert sha(spec['path']) == spec['sha256']
    out.mkdir(parents=True, exist_ok=False)
    save(out/'definition.json', dict(config=args.config, config_sha256=sha(args.config),
        models=dict(coupled=old, pooled=new), independent_test=False,
        source_sha256={p: sha(p) for p in ['src/local_goal/handoff_set_baseline.py',
            __file__, 'src/local_goal/option_handoff_benchmark.py', 'src/local_goal/option_handoff.py',
            'src/local_goal/intervention.py', 'src/local_goal/env.py']},
        physical_executor_changed=False, thresholds_changed=False))
    tasks = []
    for cohort, cases in [('fresh', cfg['evaluation_cases']), ('prior_development', cfg['regression_cases']),
        ('key', cfg['key_cases'])]:
        for method in cfg['evaluation_methods']:
            spec = old if method == 'coupled' else new if method == 'pooled' else None
            for profile in cfg['evaluation_profiles']:
                folder = out/cohort/method/profile
                for sub in ['rows', 'traces', 'events']:
                    (folder/sub).mkdir(parents=True, exist_ok=False)
                tasks.extend((case, cohort, profile, method, cfg, spec, str(folder)) for case in cases)
    rows = []
    started = time.perf_counter()
    os.environ['OMP_NUM_THREADS'] = '1'
    spawn = multiprocessing.get_context('spawn')
    lock = spawn.Lock()
    save(out/'status.json', dict(state='running', completed=0, expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
        initializer=warm_worker, initargs=(lock, str(out/'worker_startup.jsonl'))) as pool:
        for f in as_completed([pool.submit(run_episode, *t) for t in tasks]):
            row = f.result()
            rows.append(row)
            print({k: row[k] for k in ['case_id', 'cohort', 'profile', 'method', 'success',
                'geometric_contact', 'timeout', 'interventions_selected', 'selected_mode']}, flush=True)
            save(out/'status.json', dict(state='running', completed=len(rows), expected=len(tasks),
                physical_intervals=sum(r['steps'] for r in rows)))
    csv_write(out/'summary.csv', rows)
    result = dict(state='completed', episodes=len(rows), physical_intervals=sum(r['steps'] for r in rows),
        wall_s=time.perf_counter()-started, independent_test=False, actor_updates=0)
    save(out/'completed.json', result)
    save(out/'status.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
