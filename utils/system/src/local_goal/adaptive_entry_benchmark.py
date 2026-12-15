"""Predeclared full-start development comparison; physical CPU + local CUDA."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop import contrasts
from .expanded_intervention_benchmark import warm_worker


SOURCES = [__file__, 'src/local_goal/adaptive_entry.py',
    'src/local_goal/adaptive_handoff.py', 'src/local_goal/adaptive_handoff_fast.py',
    'src/local_goal/recovery_frontier.py', 'src/local_goal/conditional_fallback.py',
    'src/local_goal/final_fallback_release.py', 'src/local_goal/final_fallback_clock.py',
    'src/local_goal/intervention.py', 'src/local_goal/window_chain.py',
    'src/local_goal/plan_retention.py', 'src/local_goal/benchmark.py']


def job(case, profile, method, definition, output):
    from . import benchmark
    from .adaptive_entry import DetectedEntryEnv, FixedEntryEnv, AdaptiveEntryEnv
    from .queue_application_check import verify_application
    from .route_option_analysis import raw_trace
    cls = (DetectedEntryEnv if method == 'detected_rule' else
        AdaptiveEntryEnv if method == 'adaptive_replan' else FixedEntryEnv)

    class Env(cls):
        parameters = definition['parameters']
        entry_parameters = definition['entry_parameters']
        entry_method = method

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.conditional_selector = lambda x, d: 4 if d[0, 24] > .5 else 0

    benchmark.LocalEnv = Env
    folder = Path(output)/method/profile
    base = read(definition['base_config'])
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, base, exact_cache=True)
    records = raw_trace(row)
    choices = [r['timing']['adaptive_entry'] for r in records]
    selected = [x for x in choices if x['selected']]
    all_used, handoff, frontier = [], [], []
    for r in records:
        t = r['timing']
        assert t['adaptive_entry']['committed_input_unchanged']
        assert t['adaptive_entry']['conditional_history_appends'] == 1
        for key in ['adaptive_handoff', 'recovery_frontier']:
            c = t.get(key, {})
            if c.get('used'):
                check = c['check'] if key == 'adaptive_handoff' else c
                assert check['valid'] and check['strict_rest'] and c['executor_ok']
                assert check['full'] >= -1e-6 and check['committed_input_error'] <= 1e-8
                assert not t['planner_accepted'] and not t['executor_deadline_miss']
                assert not t['remaining_window_valid'] and not t['selected_finite']
                assert np.max(abs(np.asarray(check['next_input'])-t['scheduled_action'])) < 1e-8
                all_used.append(c)
        handoff.append(t.get('adaptive_handoff', {}))
        frontier.append(t.get('recovery_frontier', {}))
    application = verify_application(records, base)
    row.update(method=method, source_row=(folder/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
        application_check=application, entry_searches=sum(x['searched'] for x in choices),
        initial_plans=len(selected), initial_plan_ticks=[x['tick'] for x in selected],
        initial_first_families=[x['selected_first'] for x in selected],
        first_lawful_detection_tick=next((x['tick'] for x in choices if x['new_lawful_detection']), None),
        plan_dispatches=len(all_used), new_handoff_plans=sum(x.get('new_plan', False) for x in handoff),
        original_handoffs=sum(x.get('original_release', False) for x in handoff),
        tv_per_distance=row['tv']/max(row['travelled_m'], 1e-9),
        new_full_start_episode=True, independent_test=False, persistent_certified=False,
        full_async_wall_clock_revalidated=False, online_hidden_truth_used=False,
        scope='new_development_full_start_outcome_free_entry', trace_sha256=sha(row['trace']))
    save(row['source_row'], row)
    return row


def summarize(rows, cfg):
    counts = []
    for method in cfg['methods']:
        chosen = [r for r in rows if r['method'] == method]
        counts.append(dict(method=method, episodes=len(chosen),
            maps=len({r['map_group'] for r in chosen}),
            success=sum(r['success'] for r in chosen),
            contact=sum(r['geometric_contact'] for r in chosen),
            timeout=sum(r['timeout'] for r in chosen),
            conservative_flag_only=sum(r['collision'] and not r['geometric_contact'] for r in chosen),
            actual_physical_intervals=sum(r['steps'] for r in chosen),
            entry_searches=sum(r['entry_searches'] for r in chosen),
            initial_plans=sum(r['initial_plans'] for r in chosen),
            plan_dispatches=sum(r['plan_dispatches'] for r in chosen),
            new_handoff_plans=sum(r['new_handoff_plans'] for r in chosen),
            original_handoffs=sum(r['original_handoffs'] for r in chosen)))
    comparisons = [contrasts(rows, cfg['primary'], c) for c in cfg['comparators']]
    checks = [c['success_gained'] > c['success_lost'] and c['map_mean_utility_difference'] > 0
        and c['contacts_added'] == 0 and c['common_success_travel_time_change'] is not None
        and c['common_success_travel_time_change'] <= .05
        and c['common_success_tv_per_distance_change'] <= .05 for c in comparisons]
    gate = all(checks) and next(c for c in comparisons if c['comparator'] ==
        'entry_prefix')['descriptive_utility95'][0] > 0
    return dict(state='completed', episodes=len(rows), methods=counts, contrasts=comparisons,
        primary=cfg['primary'], development_actor_gate_passed=bool(gate),
        actual_physical_intervals=sum(r['steps'] for r in rows),
        maximum_accepted_application_error=max(r['application_check'][
            'maximum_accepted_application_error'] for r in rows),
        new_gpu_optimizer_updates=0, new_actor_updates=0, new_sac_training_steps=0,
        persistent_certificate_coverage=0, independent_test=False, local_gpu_only=True,
        remote_connections=0, full_async_wall_clock_revalidated=False,
        scientific_goal_achieved=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--part', choices=['integration', 'remainder'], required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    cfg, root = read(args.config), Path(args.output)
    assert cfg['local_gpu_only'] and not cfg['online_hidden_truth_used']
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    assert all(sha(path) == value for path, value in cfg['source_sha256'].items())
    cases = [c for c in cfg['cases'] if (c['map_group'] == cfg['integration_map'])
        == (args.part == 'integration')]
    root.mkdir(parents=True, exist_ok=False)
    save(root/'declaration.json', dict(timestamp=datetime.now(timezone.utc).isoformat(),
        config=args.config, config_sha256=sha(args.config), source_sha256=cfg['source_sha256'],
        argv=[sys.executable, '-X', 'utf8', *sys.argv], results_at_declaration=0,
        cases=cases, profiles=cfg['profiles'], methods=cfg['methods'],
        part=args.part, independent_test=False, new_actor_updates=0))
    tasks = []
    for method in cfg['methods']:
        for profile in cfg['profiles']:
            for name in ['rows', 'traces', 'events']:
                (root/method/profile/name).mkdir(parents=True, exist_ok=True)
            tasks.extend((case, profile, method, cfg, str(root)) for case in cases)
    ctx = multiprocessing.get_context('spawn')
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
            initializer=warm_worker, initargs=(ctx.Lock(), str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *task) for task in tasks]):
            row = future.result()
            rows.append(row)
            status = dict(state='running', completed=len(rows), expected=len(tasks),
                actual_physical_intervals=sum(r['steps'] for r in rows))
            save(root/'status.json', status)
            if len(rows) % 8 == 0 or len(rows) == len(tasks):
                print(dict(**status, latest_method=row['method']), flush=True)
    csv_write(root/'summary.csv', rows)
    result = summarize(rows, cfg)
    save(root/'completed.json', result)
    save(root/'status.json', result)
    print(dict(state='completed', methods=result['methods'],
        development_actor_gate_passed=result['development_actor_gate_passed']), flush=True)


if __name__ == '__main__':
    main()
