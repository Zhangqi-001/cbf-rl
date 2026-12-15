"""Actual map-separated paired outcomes for bounded original-backup release."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

from .common import read, save, sha, csv_write, load_base
from .exact_cache import install
from .expanded_intervention_benchmark import warm_worker
from .task_recourse import FrozenController
from .remainder_release import RemainderReleaseEnv, HORIZONS
from .intervention_data import outcome, write_trace
from .queue_application_check import verify_application
from src.stage4b.evaluate import script_for


def clone(env):
    shared = [env.callback.model, env.cfg, env.map, env.graph, env.navigator, env.delay_script]
    other = copy.deepcopy(env, {id(x): x for x in shared})
    other.callback.env = other
    assert other.planner.owner is other and other.planner.callback is other.callback
    return other


def run(env):
    records = []
    while True:
        _, _, done, truncated, _ = env.transition()
        records.append(env.last_record)
        if done or truncated:
            return records


def error(left, right):
    assert len(left) == len(right), (len(left), len(right))
    return max((float(np.max(abs(np.asarray(a[k])-b[k])))
        for a, b in zip(left, right) for k in ['state', 'state_after', 'physical_input']), default=0.)


def job(case, profile, definition, output):
    install()
    import torch
    torch.set_num_threads(1)
    cfg = read(definition['base_config'])
    root = Path(output)/case['id']/profile
    root.mkdir(parents=True, exist_ok=False)
    script, script_path = script_for(cfg, case, profile)
    controller = FrozenController(load_base('cuda'))
    env = RemainderReleaseEnv(cfg, 'frozen_sac', controller, script=script)
    controller.env = env
    options = dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed'])
    env.reset(options=options)
    started = time.perf_counter()
    reference = run(env)
    reference_outcome = outcome(env, reference, 12)
    reference_path, reference_hash = write_trace(root/'reference.jsonl.gz', reference)
    event = env.choice_event
    intervals, replay_intervals, branches = len(reference), 0, []
    no_op_error = 0.
    if event is not None:
        tick = event['tick']
        reference_suffix_outcome = outcome(env, reference[tick:], 12)
        env.reset(options=options)
        prefix = []
        while env.tick < tick:
            env.transition()
            prefix.append(env.last_record)
        replay_intervals = len(prefix)
        assert error(prefix, reference[:tick]) == 0.
        snapshot = clone(env)
        for candidate in range(len(HORIZONS)):
            branch = clone(snapshot)
            branch.forced_choice = candidate
            trace = run(branch)
            intervals += len(trace)
            label = outcome(branch, trace, 12)
            label.update(candidate=candidate, hold_request=HORIZONS[candidate],
                scheduled_remaining_steps=sum(r['timing']['remaining_window_valid'] for r in trace),
                selected_full_steps=sum(r['timing']['selected_finite'] for r in trace),
                actual_hold_ticks=branch.choice_event['hold_ticks'])
            assert branch.choice_event['x'] == event['x']
            assert branch.choice_event['descriptors'] == event['descriptors']
            if candidate == 0:
                no_op_error = error(trace, reference[tick:])
                assert no_op_error == 0.
            assert trace[0]['physical_input'] == reference[tick]['physical_input']
            assert trace[0]['state_after'] == reference[tick]['state_after']
            for r in trace:
                if r['timing']['remaining_window_valid']:
                    check = r['timing']['original_backup_remainder']['check']
                    assert check['valid'] and not r['timing']['selected_finite']
                    assert not r['timing']['planner_accepted'] and not r['timing']['executor_deadline_miss']
            label['application_check'] = verify_application(trace, cfg)
            trace_path, trace_hash = write_trace(root/f'choice_{candidate}.jsonl.gz', trace)
            label.update(trace=trace_path, trace_sha256=trace_hash,
                delta_utility=label['utility']-reference_suffix_outcome['utility'])
            branches.append(label)
            branch.close()
        snapshot.close()
        save(root/'group.json', dict(case_id=case['id'], map_group=case['map_group'],
            data_split=case['data_split'], geometry_sha256=case['geometry_sha256'],
            profile=profile, probe_tick=tick, event=event, x=event['x'],
            descriptors=event['descriptors'], outcomes=branches,
            target_present_evaluator_only=case['target_present'], offline_truth_labels_only=True))
    env.close()
    summary = dict(case_id=case['id'], map_group=case['map_group'], profile=profile,
        data_split=case['data_split'], eligible=event is not None,
        choice_tick=None if event is None else event['tick'], baseline=reference_outcome,
        reference_trace=reference_path, reference_sha256=reference_hash,
        actual_continuation_rollouts=len(branches), actual_reference_episodes=1,
        actual_intervals=intervals+replay_intervals, reference_intervals=len(reference),
        replay_prefix_intervals=replay_intervals, branch_intervals=intervals-len(reference),
        maximum_noop_error=no_op_error, outcomes=[{k:r[k] for k in ['candidate','success','contact','timeout','utility']} for r in branches],
        wall_s=time.perf_counter()-started, new_training_updates=0, independent_test=False)
    save(root/'completed.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    definition, root = read(args.config), Path(args.output)
    assert sha(definition['base_config']) == definition['base_config_sha256']
    root.mkdir(parents=True, exist_ok=False)
    save(root/'declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv],
        source_sha256={p:sha(p) for p in [__file__, 'src/local_goal/remainder_release.py']},
        horizons=HORIZONS, local_gpu_only=True, independent_test=False))
    cases = definition['data_cases'][:args.limit]
    tasks = [(c, profile, definition, str(root)) for c in cases for profile in definition['data_profiles']]
    ctx = multiprocessing.get_context('spawn')
    lock = ctx.Lock()
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=warm_worker,
            initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *t) for t in tasks]):
            result = future.result()
            summaries.append(result)
            print({k: result[k] for k in ['case_id','profile','eligible','choice_tick','actual_continuation_rollouts','actual_intervals']}, flush=True)
            save(root/'status.json', dict(state='running', completed=len(summaries), expected=len(tasks)))
    result = dict(state='completed', actual_reference_episodes=len(summaries),
        actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in summaries),
        actual_physical_intervals=sum(r['actual_intervals'] for r in summaries),
        eligible_groups=sum(r['eligible'] for r in summaries),
        maximum_noop_error=max(r['maximum_noop_error'] for r in summaries), new_training_updates=0,
        offline_labels_only=True, independent_test=False)
    save(root/'jobs.json', summaries)
    save(root/'completed.json', result)
    save(root/'status.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
