"""Matched common-delay closed-loop evaluation of the temporal selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time

import numpy as np

from .common import read, save, sha, setup, load_base, csv_write
from .route_options import OptionEnv, NAMES
from .temporal_options import TemporalController
from .reserve_benchmark import summarize_trace
from src.stage4b.evaluate import script_for
from src.stage4a.evaluate import finish_row
from src.stage4a_verification.evaluate import extra_metrics


def run_episode(case, profile, method, definition, models, folder):
    setup()
    import torch
    torch.set_num_threads(1)
    from .exact_cache import install
    install()
    cfg = read(definition['base_config'])
    model_path = None
    if method in definition['learning']['variants']:
        from .temporal_option_value import load
        model_path = Path(models)/f'{method}.pt'
        value, selector = load(model_path), 'learned'
    else:
        value = None
        selector = NAMES[read(Path(models)/'constant.json')['option']] if method == 'training_best_constant' else method
    control = TemporalController(load_base(), definition, selector, value)
    script, script_path = script_for(cfg, case, profile)
    env = OptionEnv(cfg, 'frozen_sac', control, script=script)
    control.env = env
    options = dict(case_seed=case['seed'])
    if 'dynamic_seed' in case:
        options['dynamic_seed'] = case['dynamic_seed']
    initial, _ = env.reset(options=options)
    rows = []
    started = time.perf_counter()
    while True:
        available = env.nominal.copy()
        _, _, done, timeout, _ = env.transition()
        env.last_record['last_accepted_nominal_before_interval'] = available.tolist()
        rows.append(env.last_record)
        if done or timeout:
            break
    folder = Path(folder)
    row = finish_row(env, case, method, rows, folder, initial, time.perf_counter()-started)
    row.update(extra_metrics(rows, cfg), profile=profile, mechanism=method,
        selector=selector, cohort=case.get('cohort', 'new_development'),
        map_group=case.get('map_group', case['seed']//2), target_present=env.hidden_exists,
        value_checkpoint=None if model_path is None else model_path.as_posix(),
        value_sha256=None if model_path is None else sha(model_path),
        base_checkpoint=cfg['stage3c_checkpoint'], base_sha256=sha(cfg['stage3c_checkpoint']),
        latency_script=script_path.as_posix(), latency_sha256=sha(script_path),
        base_actor_device='cpu', online_value_device='cpu',
        distance=sum(np.linalg.norm(np.asarray(r['state_after'])[:2]-r['state'][:2]) for r in rows),
        accepted_reference_intervention_energy=float(sum(np.linalg.norm((np.asarray(r['physical_input'])-
            r['last_accepted_nominal_before_interval'])/[3.5, 1.3])**2*cfg['dt'] for r in rows)),
        option_dispatch_counts=np.bincount([d['option'] for d in control.decisions], minlength=3).tolist(),
        option_selection_counts=np.bincount([d['option'] for d in control.decisions if d['selection_boundary']], minlength=3).tolist(),
        selected_option_changes=sum(a['option'] != b['option'] for a, b in zip(control.decisions, control.decisions[1:])),
        p95_selection_ms=float(np.percentile([d['selection_ms'] for d in control.decisions], 95)),
        policy_updates=0, physical_rl_training_steps=0, online_hidden_truth_used=False,
        independent_test=False, persistent_certificate_claimed=False, new_actual_episode=True)
    summarize_trace(row)
    save(folder/'rows'/f'{case["id"]}_{method}.json', row)
    env.close()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--cohort', choices=['all', 'new', 'key'], default='all')
    args = parser.parse_args()
    cfg = read(args.config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    methods = args.methods or cfg['evaluation_methods']
    assert set(methods) <= set(cfg['evaluation_methods'])
    cases = []
    if args.cohort in ['all', 'new']:
        cases += [dict(c, cohort='new_development') for c in cfg['evaluation_cases']]
    if args.cohort in ['all', 'key']:
        cases += [dict(c, cohort='historical_key', split='development_key') for c in cfg['key_cases']]
    save(out/'definition.json', dict(config=cfg, config_sha256=sha(args.config), command=sys.argv,
        cases=cases, methods=methods, models={p.name: sha(p) for p in Path(args.models).glob('*.pt')},
        paired_clock=True, independent_test=False))
    tasks = []
    for method in methods:
        for profile in cfg['evaluation_profiles']:
            folder = out/method/profile
            for sub in ['rows', 'traces', 'events']:
                (folder/sub).mkdir(parents=True)
            tasks.extend((case, profile, method, cfg, args.models, str(folder)) for case in cases)
    rows = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_episode, *task) for task in tasks]):
            row = future.result(); rows.append(row)
            print({k: row[k] for k in ['case_id', 'profile', 'method', 'success', 'geometric_contact', 'timeout', 'steps']}, flush=True)
            save(out/'status.json', dict(state='running', completed=len(rows), expected=len(tasks)))
    csv_write(out/'summary.csv', rows)
    save(out/'completed.json', dict(state='completed', episodes=len(rows),
        physical_steps=sum(r['steps'] for r in rows), wall_s=time.perf_counter()-started,
        independent_test_used=False, new_actor_updates=0))


if __name__ == '__main__':
    main()
