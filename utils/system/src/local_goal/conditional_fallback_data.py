"""Conditional future labels at the actual final fallback scheduling event."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read, save, sha, load_base
from .conditional_fallback import ConditionalFallbackEnv
from .exact_cache import install
from .expanded_intervention_benchmark import warm_worker
from .intervention_data import outcome, write_trace
from .queue_application_check import verify_application
from .remainder_release_data import clone, run, error
from .remainder_release_plots import trace as load_trace
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def job(case, profile, definition, output):
    install()
    import torch
    torch.set_num_threads(1)
    base = read(definition['base_config'])
    prior = Path(definition['prior_data'])/case['id']/profile
    root = Path(output)/case['id']/profile
    root.mkdir(parents=True, exist_ok=False)
    if not (prior/'group.json').exists():
        result = dict(case_id=case['id'], profile=profile, eligible=False,
            actual_continuation_rollouts=0, actual_intervals=0, wall_s=0.)
        save(root/'completed.json', result)
        return result
    old = read(prior/'group.json')
    for r in old['outcomes']:
        assert sha(r['trace']) == r['trace_sha256']
    script, _ = script_for(base, case, profile)
    controller = FrozenController(load_base('cuda'))
    env = ConditionalFallbackEnv(base, 'frozen_sac', controller, script=script)
    controller.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    began = perf_counter()
    prefix = []
    while env.tick < old['probe_tick']:
        env.transition()
        prefix.append(env.last_record)
    reference = load_trace(prior/'reference.jsonl.gz')
    assert error(prefix, reference[:env.tick]) == 0.
    snapshot = clone(env)
    future_count = definition['conditional_futures'] if case['target_present'] else 1
    intervals, rollouts, reused, futures = len(prefix), 0, 0, []
    richer = None
    for future in range(future_count):
        seed = None if future == 0 else definition['future_seed']+31*case['seed']+17*snapshot.tick+100003*future
        branches = []
        for choice in range(5):
            if future == 0 and choice > 0:
                label = copy.deepcopy(old['outcomes'][choice])
                label.update(reused_prior_continuation=True)
                reused += label['steps']
            else:
                branch = clone(snapshot)
                branch.forced_choice = choice
                if seed is not None:
                    branch.truth_rng = np.random.default_rng(seed)
                assert np.array_equal(branch.ego, snapshot.ego)
                assert np.array_equal(branch.target, snapshot.target)
                records = run(branch)
                intervals += len(records)
                rollouts += 1
                assert branch.choice_event['x'] == old['x']
                assert branch.choice_event['descriptors'] == old['descriptors']
                if richer is None:
                    richer = copy.deepcopy(branch.conditional_event)
                else:
                    assert richer['x'] == branch.conditional_event['x']
                    assert richer['descriptors'] == branch.conditional_event['descriptors']
                if future == 0:
                    assert error(records, reference[old['probe_tick']:]) == 0.
                assert records[0]['physical_input'] == reference[old['probe_tick']]['physical_input']
                assert records[0]['state_after'] == reference[old['probe_tick']]['state_after']
                label = outcome(branch, records, 12)
                label.update(candidate=choice, scheduled_remaining_steps=sum(
                    r['timing']['remaining_window_valid'] for r in records),
                    application_check=verify_application(records, base), reused_prior_continuation=False)
                path, digest = write_trace(root/f'future_{future}_choice_{choice}.jsonl.gz', records)
                label.update(trace=path, trace_sha256=digest)
                branch.close()
            branches.append(label)
        futures.append(dict(future_index=future, evaluator_future_rng_seed=seed, outcomes=branches))
        save(root/f'future_{future}_outcomes.json', futures[-1])
    snapshot.close()
    env.close()
    save(root/'group.json', dict(case_id=case['id'], map_group=case['map_group'],
        profile=profile, data_split=case['data_split'], geometry_sha256=case['geometry_sha256'],
        probe_tick=old['probe_tick'], x=richer['x'], descriptors=richer['descriptors'],
        original_x=old['x'], original_descriptors=old['descriptors'],
        target_present_evaluator_only=case['target_present'],
        detected_at_choice=old['event']['detected_ever'], futures=futures,
        feature_wall_ms=richer['feature_ms'], source_group=str(prior/'group.json'),
        source_sha256=sha(prior/'group.json'), online_hidden_truth_used=False))
    result = dict(case_id=case['id'], profile=profile, eligible=True,
        actual_continuation_rollouts=rollouts, actual_intervals=intervals,
        replay_prefix_intervals=len(prefix), reused_prior_intervals=reused,
        conditional_future_draws=future_count, original_noop_physical_error=0.,
        lawful_features_match_all_futures=True, wall_s=perf_counter()-began)
    save(root/'completed.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    cfg, root = read(a.config), Path(a.output)
    assert cfg['local_gpu_only'] and not cfg['online_hidden_truth_used'] and not cfg['independent_test']
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    root.mkdir(parents=True, exist_ok=False)
    sources = [__file__, 'src/local_goal/conditional_fallback.py']
    save(root/'declaration.json', dict(config=a.config, config_sha256=sha(a.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv],
        source_sha256={x:sha(x) for x in sources}, actor_updates=0,
        local_gpu_only=True, independent_test=False, offline_labels_only=True))
    cases = cfg['data_cases'][:a.limit]
    tasks = [(c, profile, cfg, str(root)) for c in cases for profile in cfg['data_profiles']]
    ctx = multiprocessing.get_context('spawn')
    lock = ctx.Lock()
    results = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx,
            initializer=warm_worker, initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *t) for t in tasks]):
            r = future.result()
            results.append(r)
            print(dict(completed=len(results), expected=len(tasks), **r), flush=True)
            save(root/'status.json', dict(state='running', completed=len(results), expected=len(tasks)))
    result = dict(state='completed', jobs=len(results), eligible_groups=sum(r['eligible'] for r in results),
        actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in results),
        actual_physical_intervals=sum(r['actual_intervals'] for r in results),
        actual_replay_prefix_intervals=sum(r.get('replay_prefix_intervals', 0) for r in results),
        reused_prior_intervals=sum(r.get('reused_prior_intervals', 0) for r in results),
        no_new_full_start_episodes=True, original_noop_physical_error=0.,
        new_actor_updates=0, independent_test=False, scientific_goal_achieved=False)
    save(root/'jobs.json', results)
    save(root/'completed.json', result)
    save(root/'status.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
