"""Fresh-map paired continuations after every candidate checkpoint is frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import sys

from .common import read, save, sha
from .expanded_fallback_data import job
from .expanded_intervention_benchmark import warm_worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.output)
    fit = read(Path(args.fit)/'completed.json')
    assert fit['state'] == 'completed' and cfg['local_gpu_only']
    assert not cfg['independent_test'] and not cfg['online_hidden_truth_used']
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    models = {k:dict(path=v['checkpoint'], sha256=v['checkpoint_sha256']) for k, v in fit['variants'].items()}
    assert all(sha(v['path']) == v['sha256'] for v in models.values())
    sources = [__file__, 'src/local_goal/expanded_fallback_data.py',
               'src/local_goal/conditional_fallback.py', 'src/local_goal/final_fallback_release.py',
               'src/local_goal/final_fallback_clock.py', 'src/local_goal/anchored_fallback_value.py']
    if args.resume:
        declaration = read(root/'declaration.json')
        assert declaration['config_sha256'] == sha(args.config)
        assert declaration['frozen_models'] == models
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root/'declaration.json', dict(timestamp=datetime.now(timezone.utc).isoformat(),
            config=args.config, config_sha256=sha(args.config), frozen_models=models,
            fit_completed_sha256=sha(Path(args.fit)/'completed.json'),
            source_sha256={p:sha(p) for p in sources}, fresh_outcomes_at_declaration=0,
            argv=[sys.executable, '-X', 'utf8', *sys.argv], new_actor_updates=0,
            statistical_scope='fresh development-map conditional continuations, not new full-start policy episodes',
            local_gpu_only=True, remote_connections=0, independent_test=False))
    cfg = dict(cfg, data_cases=cfg['fresh_cases'])
    tasks, results = [], []
    for c in cfg['data_cases']:
        for profile in cfg['data_profiles']:
            completed = root/c['id']/profile/'completed.json'
            if args.resume and completed.exists():
                results.append(read(completed))
            else:
                assert not completed.parent.exists(), 'Partial job must be reviewed before resuming'
                tasks.append((c, profile, cfg, str(root)))
    ctx = multiprocessing.get_context('spawn')
    lock = ctx.Lock()
    expected = len(tasks)+len(results)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
            initializer=warm_worker, initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *t) for t in tasks]):
            r = future.result()
            results.append(r)
            save(root/'jobs.json', results)
            status = dict(state='running', completed=len(results), expected=expected,
                actual_physical_intervals=sum(r['actual_physical_intervals'] for r in results),
                actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in results))
            save(root/'status.json', status)
            print(dict(**status, case_id=r['case_id'], profile=r['profile']), flush=True)
    result = dict(state='completed', jobs=len(results), eligible_groups=sum(r['eligible'] for r in results),
        actual_reference_episodes=len(results),
        actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in results),
        actual_physical_intervals=sum(r['actual_physical_intervals'] for r in results),
        actual_replay_prefix_intervals=sum(r['actual_replay_prefix_intervals'] for r in results),
        actual_reference_intervals=sum(r['reference_intervals'] for r in results),
        actual_branch_intervals=sum(r['actual_branch_intervals'] for r in results),
        original_noop_physical_error=max(r['original_noop_physical_error'] for r in results),
        new_actor_updates=0, new_sac_training_steps=0,
        independent_test=False, scientific_goal_achieved=False)
    assert result['actual_physical_intervals'] == sum(result[k] for k in [
        'actual_replay_prefix_intervals', 'actual_reference_intervals', 'actual_branch_intervals'])
    save(root/'completed.json', result)
    save(root/'status.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
