"""A new, predeclared full-start experiment after secondary development signal.

This does not override the earlier primary candidate's failed promotion gate.
All compared selectors and weights are frozen before these new maps are run.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from .common import read, save, sha, csv_write
from .expanded_intervention_benchmark import warm_worker
from .expanded_fallback_baseline_audit import interval


class RuleDefaultSelector:
    def __init__(self, checkpoint):
        from .paired_effect_value import EffectArraySelector
        self.inner = EffectArraySelector(checkpoint)
        self.last_details = None

    def __call__(self, x, d):
        original = self.inner(x, d)
        choice = original if original != 0 else (4 if d[0, 24] > .5 else 0)
        self.last_details = dict(self.inner.last_details, original_choice=original, final_choice=choice)
        return choice


def job(case, profile, method, definition, output):
    from . import benchmark
    from .conditional_fallback import ConditionalFallbackEnv
    from .queue_application_check import verify_application
    from .route_option_analysis import raw_trace
    spec = definition['methods'][method]
    selector = None
    if spec['kind'] in ['hurdle', 'prior', 'prior_rule_default']:
        assert sha(spec['checkpoint']) == spec['checkpoint_sha256']
        if spec['kind'] == 'hurdle':
            from .anchored_fallback_value import ArraySelector
        elif spec['kind'] == 'prior':
            from .paired_effect_value import EffectArraySelector as ArraySelector
        else:
            ArraySelector = RuleDefaultSelector
        selector = ArraySelector(spec['checkpoint'])
    elif spec['kind'] == 'detected':
        selector = lambda x, d: 4 if d[0, 24] > .5 else 0
    elif spec['kind'] == 'fixed':
        selector = lambda x, d: spec['choice']
    captured = []

    class Env(ConditionalFallbackEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.conditional_selector = selector

        def close(self):
            captured.append((self.choice_event, self.conditional_event))
            return super().close()

    benchmark.LocalEnv = Env
    folder = Path(output)/method/profile
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder,
                            read(definition['base_config']), exact_cache=True)
    records = raw_trace(row)
    assert len(captured) == 1
    for r in records:
        if r['timing']['remaining_window_valid']:
            t = r['timing']
            assert t['original_backup_remainder']['check']['valid']
            assert not t['selected_finite'] and not t['planner_accepted'] and not t['executor_deadline_miss']
    row.update(method=method, release_choice=captured[0][0], conditional_event=captured[0][1],
        remaining_scheduled=sum(r['timing']['remaining_window_valid'] for r in records),
        application_check=verify_application(records, read(definition['base_config'])),
        value_predictions=getattr(selector, 'last_details', None),
        value_checkpoint=spec.get('checkpoint'), value_checkpoint_sha256=spec.get('checkpoint_sha256'),
        source_row=str(folder/'rows'/f'{case["id"]}_frozen_sac.json'),
        independent_test=False, new_full_start_episode=True, persistent_certified=False,
        full_async_wall_clock_revalidated=False, online_hidden_truth_used=False,
        trace_sha256=sha(row['trace']), scope='new_development_full_start_frozen_secondary_candidate')
    save(row['source_row'], row)
    return row


def contrasts(rows, primary, comparator):
    base = {(r['case_id'], r['profile']):r for r in rows if r['method'] == comparator}
    pairs = [(r, base[r['case_id'], r['profile']]) for r in rows if r['method'] == primary]
    assert all(a[k] == b[k] for a, b in pairs for k in
               ['seed', 'dynamic_seed', 'geometry_sha256', 'latency_sha256', 'checkpoint_sha256'])
    maps = np.asarray([a['map_group'] for a, b in pairs])
    success = np.asarray([int(a['success'])-int(b['success']) for a, b in pairs])
    utility = np.asarray([(float(a['success'])-float(a['geometric_contact'])-.1*float(a['timeout'])-.001*a['steps'])-
                         (float(b['success'])-float(b['geometric_contact'])-.1*float(b['timeout'])-.001*b['steps'])
                         for a, b in pairs])
    sm = np.asarray([success[maps == m].mean() for m in sorted(set(maps))])
    um = np.asarray([utility[maps == m].mean() for m in sorted(set(maps))])
    common = [(a, b) for a, b in pairs if a['success'] and b['success']]
    extra = {}
    for k, transform in [('travel_time', lambda a:a['steps']),
                         ('tv_per_distance', lambda a:a['tv']/max(a['travelled_m'], 1e-9)),
                         ('intervention_energy', lambda a:a['intervention_energy'])]:
        av = np.asarray([transform(a) for a, b in common])
        bv = np.asarray([transform(b) for a, b in common])
        extra['common_success_'+k+'_change'] = float(av.mean()/bv.mean()-1) if len(bv) and bv.mean() > 1e-10 else None
    result = dict(method=primary, comparator=comparator, episodes=len(pairs), maps=len(set(maps)),
        map_mean_success_difference=float(sm.mean()), descriptive_success95=interval(sm),
        map_mean_utility_difference=float(um.mean()), descriptive_utility95=interval(um),
        success_gained=int((success > 0).sum()), success_lost=int((success < 0).sum()),
        contacts_added=sum(a['geometric_contact'] and not b['geometric_contact'] for a, b in pairs),
        contacts_removed=sum(b['geometric_contact'] and not a['geometric_contact'] for a, b in pairs),
        common_success_episodes=len(common), **extra)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    cfg, root = read(args.config), Path(args.output)
    assert cfg['local_gpu_only'] and not cfg['independent_test'] and not cfg['online_hidden_truth_used']
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    root.mkdir(parents=True, exist_ok=False)
    sources = [__file__, 'src/local_goal/conditional_fallback.py',
               'src/local_goal/anchored_fallback_value.py', 'src/local_goal/paired_effect_value.py',
               'src/local_goal/final_fallback_release.py', 'src/local_goal/final_fallback_clock.py']
    save(root/'declaration.json', dict(timestamp=datetime.now(timezone.utc).isoformat(),
        config=args.config, config_sha256=sha(args.config), source_sha256={p:sha(p) for p in sources},
        argv=[sys.executable, '-X', 'utf8', *sys.argv], results_at_declaration=0,
        methods=cfg['methods'], cases=cfg['cases'], primary=cfg['primary'],
        candidate_selected_from=cfg['candidate_selected_from'], independent_test=False,
        local_gpu_only=True, remote_connections=0, new_actor_updates=0,
        simulation_delay_scope='common exogenous services; model inference is measured but not a true asynchronous servo'))
    tasks = []
    for method in cfg['methods']:
        for profile in cfg['profiles']:
            for name in ['rows', 'traces', 'events']:
                (root/method/profile/name).mkdir(parents=True, exist_ok=True)
            tasks.extend((c, profile, method, cfg, str(root)) for c in cfg['cases'])
    ctx = multiprocessing.get_context('spawn')
    lock = ctx.Lock()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
            initializer=warm_worker, initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *t) for t in tasks]):
            row = future.result()
            rows.append(row)
            status = dict(state='running', completed=len(rows), expected=len(tasks),
                          actual_physical_intervals=sum(r['steps'] for r in rows))
            save(root/'status.json', status)
            if len(rows) % 10 == 0 or len(rows) == len(tasks):
                print(dict(**status, method=row['method']), flush=True)
    counts = []
    for method in cfg['methods']:
        selected = [r for r in rows if r['method'] == method]
        counts.append(dict(method=method, episodes=len(selected), maps=len({r['map_group'] for r in selected}),
            success=sum(r['success'] for r in selected), contact=sum(r['geometric_contact'] for r in selected),
            timeout=sum(r['timeout'] for r in selected),
            conservative_flags_only=sum(r['collision'] and not r['geometric_contact'] for r in selected),
            actual_physical_intervals=sum(r['steps'] for r in selected)))
    comparisons = [contrasts(rows, method, comparator) for method in cfg['methods']
                   for comparator in ['detected_rule', 'fixed_12'] if method != comparator]
    primary = [r for r in comparisons if r['method'] == cfg['primary']]
    passed = all(r['success_gained'] > r['success_lost'] and r['map_mean_utility_difference'] > 0 and
        r['contacts_added'] == 0 and r['common_success_travel_time_change'] <= .05 and
        r['common_success_tv_per_distance_change'] <= .05 for r in primary)
    passed &= next(r for r in primary if r['comparator'] == 'fixed_12')['descriptive_utility95'][0] > 0
    csv_write(root/'summary.csv', rows)
    csv_write(root/'counts.csv', counts)
    save(root/'contrasts.json', comparisons)
    result = dict(state='completed', episodes=len(rows), methods=counts, contrasts=comparisons,
        primary=cfg['primary'], development_actor_gate_passed=bool(passed),
        actual_physical_intervals=sum(r['steps'] for r in rows),
        new_gpu_optimizer_updates=0, new_actor_updates=0, new_sac_training_steps=0,
        persistent_certificate_coverage=0, independent_test=False,
        full_async_wall_clock_revalidated=False, scientific_goal_achieved=False)
    save(root/'completed.json', result)
    save(root/'status.json', result)
    print(dict(state='completed', methods=counts, actor_gate=passed), flush=True)


if __name__ == '__main__':
    main()
