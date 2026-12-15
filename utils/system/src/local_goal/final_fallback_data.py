"""Paired outcomes at the final reviewed fallback boundary on declared maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys

from .common import read, save, sha
from .expanded_intervention_benchmark import warm_worker
from .final_fallback_pilot import job
from .remainder_release import HORIZONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.output)
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    assert cfg['local_gpu_only'] and not cfg['online_hidden_truth_used']
    assert not cfg['independent_test']
    root.mkdir(parents=True, exist_ok=False)
    sources = [__file__, 'src/local_goal/final_fallback_clock.py',
        'src/local_goal/final_fallback_release.py', 'src/local_goal/final_fallback_pilot.py',
        'src/local_goal/remainder_release_data.py', 'src/local_goal/remainder_release.py',
        'src/local_goal/original_backup_remainder.py']
    save(root/'declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv],
        source_sha256={p: sha(p) for p in sources}, horizons=HORIZONS,
        local_gpu_only=True, remote_connections=0, independent_test=False,
        selection_boundary='after pending plan and executor deadline review; before dispatch',
        descriptor_baseline='actual reviewed planner prefix or actual fresh feedback',
        model_transfer_from_old_boundary=False))
    snapshot = root/'source_snapshot'
    snapshot.mkdir()
    import shutil
    for source in [*sources, args.config]:
        shutil.copy2(source, snapshot/Path(source).name)
    context = multiprocessing.get_context('spawn')
    lock = context.Lock()
    tasks = [(c, profile, cfg, str(root))
        for c in cfg['data_cases'] for profile in cfg['data_profiles']]
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
            initializer=warm_worker, initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *task) for task in tasks]):
            result = future.result()
            summaries.append(result)
            print({k: result[k] for k in ['case_id', 'profile', 'eligible',
                'choice_tick', 'actual_continuation_rollouts', 'actual_intervals']}, flush=True)
            save(root/'status.json', dict(state='running', completed=len(summaries),
                expected=len(tasks)))
    completed = dict(state='completed', actual_reference_episodes=len(summaries),
        actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in summaries),
        actual_physical_intervals=sum(r['actual_intervals'] for r in summaries),
        eligible_groups=sum(r['eligible'] for r in summaries),
        maximum_noop_error=max(r['maximum_noop_error'] for r in summaries),
        new_training_updates=0, offline_labels_only=True, independent_test=False,
        local_gpu_only=True, goal_status='active')
    save(root/'jobs.json', summaries)
    save(root/'completed.json', completed)
    save(root/'status.json', completed)
    print(completed, flush=True)


if __name__ == '__main__':
    main()
