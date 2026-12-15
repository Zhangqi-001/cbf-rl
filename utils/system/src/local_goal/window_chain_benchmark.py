"""Actual matched-policy closed loops for the finite multi-window experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import gzip
import json
import shutil
import sys
import time

import numpy as np

from .common import read, save, sha, csv_write, setup
from .window_chain import WindowChainEnv


def summarize(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as f:
        records = [json.loads(line) for line in f]
    times = [r['timing'] for r in records]
    chain = [t['window_chain'] for t in times if 'window_chain' in t]
    duration = [t['measured_complete_chain_wall_ms'] for t in times]
    distance = sum(np.linalg.norm(np.array(r['state_after'][:2])-r['state'][:2]) for r in records)
    row.update(selected_nonfinite_steps=sum(not t['selected_finite'] for t in times),
        scheduled_chain_passed_steps=sum(t.get('scheduled_chain_passed', False) for t in times),
        feedback_chain_finite_steps=sum(r['composition_finite'] for r in chain),
        feedback_no_eligible_steps=sum(r['eligible_prefixes'] == 0 for r in chain),
        reference_fallback_steps=sum(r['reference_fallback'] for r in chain),
        original_library_empty_steps=sum(r['original_finite_branches'] == 0 for r in chain),
        expanded_library_empty_steps=sum(r['expanded_finite_branches'] == 0 for r in chain),
        planner_chain_rejections=sum(t.get('switch_recheck', {}).get('chain_passed') is False for t in times),
        selected_added_feedback_steps=sum(r['selected_first'] in [
            'forecast_1.2','forecast_1.6','forecast_2.0','arc_-0.65','arc_-0.35','arc_0.35','arc_0.65']
            and not t['planner_accepted'] and not t['executor_deadline_miss']
            for t, r in [(t, t['window_chain']) for t in times if 'window_chain' in t]),
        suffix_switch_scheduled_steps=sum(t.get('scheduled_chain_passed', False)
            and not t['planner_accepted'] and t['window_chain']['selected_first'] != t['window_chain']['selected_suffix']
            for t in times if 'window_chain' in t),
        distance=float(distance), tv_per_distance=row['tv']/max(float(distance), 1e-12),
        measured_sync_chain_p95_ms=float(np.percentile(duration,95)),
        measured_sync_chain_p99_ms=float(np.percentile(duration,99)),
        measured_sync_chain_over80_steps=sum(v > 80 for v in duration),
        bank_parity_checks=sum('chain_bank_parity' in t for t in times),
        maximum_bank_state_error=max((t['chain_bank_parity']['state_error'] for t in times
            if 'chain_bank_parity' in t), default=0.),
        maximum_bank_control_error=max((t['chain_bank_parity']['control_error'] for t in times
            if 'chain_bank_parity' in t), default=0.))
    return row


def episode(case, mechanism, profile, output, cfg, declaration):
    from . import benchmark
    benchmark.LocalEnv = WindowChainEnv
    WindowChainEnv.mechanism = mechanism
    WindowChainEnv.parameters = declaration['parameters']
    WindowChainEnv.parity_ticks = declaration['parity_ticks']
    row = benchmark.episode(case, 'frozen_sac', None, profile, output, cfg, exact_cache=True)
    row.update(mechanism=mechanism, independent_test=False, online_hidden_truth_used=False,
               scope='development_only_finite_window_composition')
    summarize(row)
    save(Path(output)/'rows'/f'{case["id"]}_frozen_sac.json', row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_window_chain_20261108.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--cohort', choices=['key','fresh'], default='key')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--profiles', nargs='+')
    parser.add_argument('--mechanisms', nargs='+')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    setup(True)
    d = read(args.config)
    cfg = read(d['base_config'])
    cases = d[args.cohort+'_cases']
    if args.cases:
        assert set(args.cases) <= {c['id'] for c in cases}
        cases = [c for c in cases if c['id'] in args.cases]
    # The unchanged scene generator intentionally has no hidden target in
    # family zero. Validate the declaration before submitting any episode.
    for case in cases:
        if 'target_present' in case:
            assert case['target_present'] == bool((case['seed']//2)%3 and case['seed']%2), case['id']
    modes, profiles = args.mechanisms or d['mechanisms'], args.profiles or d['profiles']
    assert set(modes) <= set(d['mechanisms']) and set(profiles) <= set(d['profiles'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    definition = dict(declaration_sha256=sha(args.config), base_config_sha256=sha(d['base_config']),
        cases=cases, mechanisms=modes, profiles=profiles, cohort=args.cohort,
        checkpoint=cfg['stage3c_checkpoint'], checkpoint_sha256=sha(cfg['stage3c_checkpoint']),
        policy_updates=0, online_hidden_truth_used=False)
    if (output/'definition.json').exists():
        assert read(output/'definition.json') == definition
    else:
        save(output/'definition.json', definition)
        save(output/'config.json', cfg)
        import torch
        from src.stage3d import native
        assert native.lib is not None
        save(output/'runtime.json', dict(command=sys.argv, python=sys.version,
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
            native_loaded=True, workers=args.workers, policy_device='local_cuda', local_only=True))
        files = [Path(__file__).resolve().relative_to(Path.cwd()), Path('src/local_goal/window_chain.py'),
                 Path('tools/declare_window_chain.py'), Path(args.config)]
        for p in files:
            dest = output/'implementation_source'/p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        save(output/'implementation_sha256.json', {p.as_posix():sha(p) for p in files})
    pending = []
    for mode in modes:
        for profile in profiles:
            folder = output/mode/profile
            for sub in ['rows','traces','events']:
                (folder/sub).mkdir(parents=True, exist_ok=True)
            for case in cases:
                rowpath = folder/'rows'/f'{case["id"]}_frozen_sac.json'
                if not rowpath.exists():
                    pending.append((case, mode, profile, str(folder), cfg, d))
    expected = len(modes)*len(profiles)*len(cases)
    done = expected-len(pending)
    started = time.perf_counter()
    save(output/'status.json',dict(completed=done, expected=expected, state='running'))
    pool = ProcessPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(episode,*task) for task in pending]
    try:
        for future in as_completed(futures):
            row = future.result()
            done += 1
            print(json.dumps({k:row[k] for k in ['case_id','mechanism','profile','success',
                'geometric_contact','timeout','steps','scheduled_chain_passed_steps',
                'measured_sync_chain_p95_ms']}, ensure_ascii=False), flush=True)
            save(output/'status.json',dict(completed=done,expected=expected,state='running'))
    except BaseException:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    rows = [read(p) for p in sorted(output.glob('*/*/rows/*.json'))]
    assert len(rows) == expected
    csv_write(output/'summary.csv', rows)
    save(output/'completed.json',dict(episodes=len(rows), newly_run_episodes=len(pending),
        steps=sum(r['steps'] for r in rows), wall_s=time.perf_counter()-started,
        independent_test=False, policy_updates=0, persistent_certified_steps=0))
    save(output/'status.json',dict(completed=done,expected=expected,state='completed'))


if __name__ == '__main__':
    main()
