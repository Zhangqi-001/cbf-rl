"""Replay actual static failures and capture the unchanged seven-branch selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from .common import read, save, sha, csv_write
from .env import LocalEnv
from .multifuture_analysis import physical_error
from .route_option_analysis import raw_trace
from .expanded_intervention_benchmark import warm_worker
from src.stage3e.execution import feedback


def finite_list(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def job(case, profile, source_row, config, output):
    from . import benchmark
    captures = []

    def capture(frame, event, result):
        if event != 'return' or frame.f_code is not feedback.__code__:
            return
        data = frame.f_locals
        captures.append(dict(tick=int(data['belief'].tick),
            state=data['state'].tolist(), committed_input=data['current'].tolist(),
            chosen=int(data['chosen']), control=data['controls'][0, data['chosen']].tolist(),
            static=finite_list(data['static']), full=finite_list(data['full']),
            immediate=finite_list(data['immediate']), cost=finite_list(data['cost']),
            route=finite_list(data['route']), full_ok=data['full_ok'].tolist(),
            short_ok=data['short_ok'].tolist(), rest=data['rest'].tolist(),
            original_fallback_score=finite_list(data['immediate']-.01*data['cost']),
            all_costs_nonfinite=bool(not np.isfinite(data['cost']).any()),
            fallback=result['scope'] == 'best_effort_no_valid_backup'))

    class ProfiledEnv(LocalEnv):
        def decide(self, observation):
            previous = sys.getprofile()
            assert previous is None
            sys.setprofile(capture)
            try:
                return super().decide(observation)
            finally:
                sys.setprofile(previous)

    benchmark.LocalEnv = ProfiledEnv
    folder = Path(output)/case['id']/profile
    for sub in ['rows', 'traces', 'events']:
        (folder/sub).mkdir(parents=True, exist_ok=False)
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, read(config), exact_cache=True)
    old = read(source_row)
    error = physical_error(raw_trace(row), raw_trace(old))
    assert error == 0
    save(folder/'feedback_banks.json', captures)
    banks = []
    for c in captures:
        chosen = c['chosen']
        banks.append(dict(case_id=case['id'], profile=profile, tick=c['tick'], fallback=c['fallback'],
            chosen=chosen, chosen_acceleration=c['control'][0], chosen_curvature=c['control'][1],
            chosen_static=c['static'][chosen], chosen_full=c['full'][chosen],
            chosen_immediate=c['immediate'][chosen], chosen_cost=c['cost'][chosen],
            all_costs_nonfinite=c['all_costs_nonfinite'],
            static_safe_branches=sum(v is not None and v >= -1e-6 for v in c['static']),
            brake_static=c['static'][6], brake_immediate=c['immediate'][6],
            brake_full=c['full'][6], brake_acceleration=c['control'][0] if chosen == 6 else None))
    csv_write(folder/'feedback_summary.csv', banks)
    result = dict(case_id=case['id'], profile=profile, physical_error_vs_saved_baseline=error,
        physical_intervals=row['steps'], source_row=source_row, replay_row=row,
        captured_feedback_boundaries=len(captures), banks=(folder/'feedback_banks.json').as_posix(),
        physical_run=True, online_hidden_truth_used=False, actor_updates=0)
    save(folder/'completed.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    parent = Path('results/local_handoff_calibration_20261109')
    cfg_path = 'configs/local_handoff_set_baseline_20261109.json'
    cfg = read(cfg_path)
    failures = [r for r in read(parent/'analysis_v1/fresh_baseline_contact_types.json') if r['kind'] == 'static']
    cases = {c['id']: c for c in cfg['evaluation_cases']}
    tasks = []
    for f in failures:
        row = parent/'evaluation_v1/fresh/base_sac'/f['profile']/'rows'/f'{f["case_id"]}_frozen_sac.json'
        tasks.append((cases[f['case_id']], f['profile'], row.as_posix(), cfg['base_config'], str(out)))
    save(out/'declaration.json', dict(source_sha256=sha(__file__), cases=failures,
        original_feedback_source_sha256=sha('src/stage3e/execution.py'),
        original_clock_source_sha256=sha('src/stage4a_verification/controlled_clock.py'),
        task='capture actual unchanged feedback branch scores; no control modification',
        independent_test_used=False, local_gpu_only=True, new_optimizer_updates=0))
    spawn = multiprocessing.get_context('spawn')
    lock = spawn.Lock()
    results = []
    with ProcessPoolExecutor(max_workers=3, mp_context=spawn, initializer=warm_worker,
        initargs=(lock, str(out/'worker_startup.jsonl'))) as pool:
        for f in as_completed([pool.submit(job, *t) for t in tasks]):
            result = f.result()
            results.append(result)
            print({k: result[k] for k in ['case_id', 'profile', 'physical_intervals', 'physical_error_vs_saved_baseline']}, flush=True)
    result = dict(state='completed', episodes=len(results), physical_intervals=sum(r['physical_intervals'] for r in results),
        replay_physical_error=max(r['physical_error_vs_saved_baseline'] for r in results),
        independent_test_used=False, actor_updates=0, source_sha256=sha(__file__))
    save(out/'completed.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
