"""Frozen corrected-boundary policies, reusing the identical passive reference."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

from .common import read, save, sha, csv_write
from .expanded_intervention_benchmark import warm_worker


def job(*args):
    from . import remainder_release_benchmark as benchmark
    from . import remainder_release_value as value
    from .final_fallback_release import FinalFallbackReleaseEnv
    original = value.ArraySelector
    selectors = []

    class TimedSelector(original):
        def __init__(self, *arguments, **keywords):
            super().__init__(*arguments, **keywords)
            self.measured_selection_wall_ms = []
            selectors.append(self)

        def __call__(self, x, descriptors):
            began = perf_counter()
            result = super().__call__(x, descriptors)
            self.measured_selection_wall_ms.append(1000*(perf_counter()-began))
            return result

    benchmark.RemainderReleaseEnv = FinalFallbackReleaseEnv
    value.ArraySelector = TimedSelector
    try:
        row = benchmark.job(*args)
    finally:
        value.ArraySelector = original
    row.update(corrected_final_fallback_boundary=True, new_full_start_episode=True,
        value_selection_wall_ms=[duration for s in selectors for duration in s.measured_selection_wall_ms])
    save(row['source_row'], row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--previous-evaluation', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.output)
    fit = read(Path(args.fit)/'completed.json')
    assert read(root.parent/'analysis_v1/evaluation_gate_result.json')['passed']
    assert sha(fit['checkpoint']) == fit['checkpoint_sha256']
    root.mkdir(parents=True, exist_ok=False)
    methods = dict(bounded_expiry=dict(choice=4, checkpoint=None),
        detected_release=dict(choice=0, checkpoint=None),
        learned_release=dict(choice=0, checkpoint=fit['checkpoint']))
    sources = [__file__, 'src/local_goal/final_fallback_release.py',
        'src/local_goal/final_fallback_clock.py', 'src/local_goal/remainder_release_benchmark.py',
        'src/local_goal/remainder_release_value.py']
    save(root/'declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv], methods=methods,
        source_sha256={p: sha(p) for p in sources},
        checkpoint=fit['checkpoint'], checkpoint_sha256=fit['checkpoint_sha256'],
        previous_evaluation=args.previous_evaluation,
        reused_baseline='passive_baseline with identical physics; no-op historical parity passed on 96 full references',
        baseline_choice_metadata_reused=False, baseline_runtime_from_earlier_execution=True,
        independent_test=False, local_gpu_only=True, online_hidden_truth_used=False))
    wanted = {(c['id'], profile) for c in cfg['evaluation_cases'] for profile in cfg['evaluation_profiles']}
    results = []
    for path in sorted((Path(args.previous_evaluation)/'passive_baseline').glob('*/rows/*.json')):
        row = copy.deepcopy(read(path))
        if (row['case_id'], row['profile']) not in wanted:
            continue
        assert sha(row['trace']) == row['trace_sha256']
        destination = root/'passive_baseline'/row['profile']/'rows'/path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        row.update(source_row=destination.as_posix(), reference_source_row=path.as_posix(),
            release_choice=None, new_full_start_episode=False, reused_passive_reference=True,
            value_selection_wall_ms=[], choice_metadata_reused=False)
        save(destination, row)
        results.append(row)
    assert len(results) == len(wanted)
    tasks = []
    for method, spec in methods.items():
        for profile in cfg['evaluation_profiles']:
            for name in ['rows', 'traces', 'events']:
                (root/method/profile/name).mkdir(parents=True, exist_ok=True)
            tasks.extend((case, profile, method, spec['choice'], spec['checkpoint'], cfg, str(root))
                for case in cfg['evaluation_cases'])
    context = multiprocessing.get_context('spawn')
    lock = context.Lock()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=warm_worker,
            initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *task) for task in tasks]):
            row = future.result()
            results.append(row)
            print({k: row[k] for k in ['method', 'case_id', 'profile', 'success',
                'geometric_contact', 'timeout', 'remaining_scheduled']}, flush=True)
            save(root/'status.json', dict(state='running', new_episodes_completed=len(results)-len(wanted),
                expected_new_episodes=len(tasks), reused_reference_episodes=len(wanted)))
    csv_write(root/'summary.csv', results)
    save(root/'completed.json', dict(state='completed', episodes=len(results),
        new_full_start_episodes=len(tasks), reused_reference_episodes=len(wanted),
        new_physical_intervals=sum(r['steps'] for r in results if r['new_full_start_episode']),
        reused_reference_intervals=sum(r['steps'] for r in results if not r['new_full_start_episode']),
        methods=['passive_baseline', *methods], new_gpu_optimizer_updates=0, actor_updates=0,
        independent_test=False, scientific_goal_achieved=False))
    save(root/'status.json', read(root/'completed.json'))
    print(read(root/'completed.json'), flush=True)


if __name__ == '__main__':
    main()
