"""Common-clock paired development experiments for occupancy-aware routes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .common import read, save, sha, setup, csv_write
from .forecast_route import RouteDiagnosticEnv
from .reserve_benchmark import summarize_trace


def run_episode(case, mechanism, profile, folder, cfg, declaration):
    from . import benchmark
    benchmark.LocalEnv = RouteDiagnosticEnv
    RouteDiagnosticEnv.mechanism = mechanism
    RouteDiagnosticEnv.parameters = declaration['route_parameters']
    RouteDiagnosticEnv.parity_ticks = declaration['parity_ticks']
    method = 'nonlearning_reference' if mechanism == 'aligned_route_tracker' else 'frozen_sac'
    row = benchmark.episode(case, method, None, profile, folder, cfg,
                            exact_cache=True, record_features=True)
    row.update(mechanism=mechanism, evaluation_scope='development_route_diagnostic',
               policy_updates=0, online_hidden_truth_used=False)
    summarize_trace(row)
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        timings = [json.loads(line)['timing'] for line in stream]
    updates = [t['forecast_route']['update'] for t in timings
               if t.get('forecast_route', {}).get('update') is not None]
    row.update(route_updates=len(updates),
        route_compute_total_ms=sum(u['route_compute_ms'] for u in updates),
        route_compute_p95_ms=float(np.percentile([u['route_compute_ms'] for u in updates], 95)) if updates else None,
        matched_navigation_pointers=mechanism.startswith('aligned_route'),
        actor_used=mechanism != 'aligned_route_tracker')
    save(Path(folder)/'rows'/f'{case["id"]}_{method}.json', row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_forecast_route_20261108.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--profiles', nargs='+')
    parser.add_argument('--mechanisms', nargs='+')
    args = parser.parse_args()
    setup(True)
    declaration = read(args.config)
    cfg = read(declaration['base_config'])
    case_ids = args.cases or declaration['cases']
    profiles = args.profiles or declaration['profiles']
    mechanisms = args.mechanisms or declaration['mechanisms']
    assert set(case_ids) <= set(declaration['cases'])
    assert set(profiles) <= set(declaration['profiles'])
    assert set(mechanisms) <= set(declaration['mechanisms'])
    cases = [dict(c, split='development_route', verification_split='development_route')
             for c in cfg['development_cases'] if c['id'] in case_ids]
    assert len(cases) == len(case_ids)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    definition = dict(declaration=declaration, cases=cases, profiles=profiles,
        mechanisms=mechanisms, base_config_sha256=sha(declaration['base_config']),
        declaration_sha256=sha(args.config), checkpoint=cfg['stage3c_checkpoint'],
        checkpoint_sha256=sha(cfg['stage3c_checkpoint']), command=sys.argv, policy_updates=0)
    if (output/'definition.json').exists():
        previous = read(output/'definition.json')
        assert {k:v for k,v in previous.items() if k != 'command'} == {k:v for k,v in definition.items() if k != 'command'}
    else:
        save(output/'definition.json', definition)
        save(output/'config.json', cfg)
        import platform
        import torch
        from src.stage3d import native
        save(output/'runtime.json', dict(python=sys.version, platform=platform.platform(),
            numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), native_rollouts=native.lib is not None,
            cpu_workers=args.workers))
        modules = ['local_goal', 'stage2', 'stage2b', 'stage3a', 'stage3b',
                   'stage3c', 'stage3d', 'stage3e', 'stage4a', 'stage4b', 'stage4a_verification']
        sources = [p for m in modules for p in (Path('src')/m).iterdir()
                   if p.is_file() and p.suffix in ('.py', '.c', '.so')]
        for source in sources:
            target = output/'source'/source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        save(output/'source_sha256.json', {p.as_posix(): sha(p) for p in sources})
    tasks = []
    for mechanism in mechanisms:
        for profile in profiles:
            folder = output/mechanism/profile
            for sub in ['rows', 'traces', 'events']:
                (folder/sub).mkdir(parents=True, exist_ok=True)
            for case in cases:
                method = 'nonlearning_reference' if mechanism == 'aligned_route_tracker' else 'frozen_sac'
                if not (folder/'rows'/f'{case["id"]}_{method}.json').exists():
                    tasks.append((case, mechanism, profile, str(folder), cfg, declaration))
    expected = len(cases)*len(profiles)*len(mechanisms)
    completed = expected-len(tasks)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_episode, *task) for task in tasks]):
            row = future.result()
            completed += 1
            print(json.dumps({k:row[k] for k in ['case_id','mechanism','profile','success',
                'geometric_contact','timeout','steps','selected_nonfinite_steps','wall_s']}), flush=True)
            save(output/'status.json', dict(completed=completed, expected=expected,
                state='completed' if completed == expected else 'running'))
    rows = [read(p) for p in sorted(output.glob('*/*/rows/*.json'))]
    assert len(rows) == expected
    csv_write(output/'summary.csv', rows)
    save(output/'completed.json', dict(episodes=len(rows), new_episodes=len(tasks),
        physical_steps=sum(r['steps'] for r in rows), wall_s=time.perf_counter()-start,
        independent_test=False, policy_updates=0, complete_grid=True))


if __name__ == '__main__':
    main()
