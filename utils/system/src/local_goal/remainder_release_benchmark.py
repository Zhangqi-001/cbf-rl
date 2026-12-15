"""Frozen policies and release baselines on predeclared fresh development maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys

from .common import read, save, sha, csv_write
from .expanded_intervention_benchmark import warm_worker
from .remainder_release import RemainderReleaseEnv
from .route_option_analysis import raw_trace
from .queue_application_check import verify_application


class RuleSelector:
    def __init__(self, mode):
        self.mode=mode
        self.calls=0

    def __call__(self, x, d):
        self.calls+=1
        if self.mode=='detected_release':
            return 4 if d[0,24] > .5 else 0
        assert self.mode=='progress_release'
        return 4 if d[4,17] > d[0,17] else 0


def job(case, profile, method, choice, checkpoint, definition, output):
    from . import benchmark
    selector = None
    if checkpoint:
        from .remainder_release_value import ArraySelector
        selector = ArraySelector(checkpoint)
    elif method in ['detected_release','progress_release']:
        selector = RuleSelector(method)
    captured = []

    class Env(RemainderReleaseEnv):
        forced_choice = choice

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.release_value_selector = selector

        def close(self):
            captured.append(self.choice_event)
            return super().close()

    benchmark.LocalEnv = Env
    folder = Path(output)/method/profile
    cfg = read(definition['base_config'])
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, cfg, exact_cache=True)
    records = raw_trace(row)
    check = verify_application(records, cfg)
    remaining = [r for r in records if r['timing']['remaining_window_valid']]
    assert len(captured) == 1
    for r in remaining:
        t = r['timing']
        detail = t['original_backup_remainder']['check']
        assert detail['valid'] and detail['end_tick'] > round(r['t']/cfg['dt'])
        assert not t['selected_finite'] and not t['planner_accepted'] and not t['executor_deadline_miss']
    row.update(method=method, source_row=str(folder/'rows'/f'{case["id"]}_frozen_sac.json'),
        trace_sha256=sha(row['trace']), release_choice=captured[0],
        application_check=check, remaining_scheduled=len(remaining),
        fixed_choice=choice if not checkpoint else None, value_checkpoint=checkpoint,
        value_checkpoint_sha256=sha(checkpoint) if checkpoint else None,
        decision_calls=selector.calls if selector else 0,
        value_calls=selector.calls if checkpoint else 0,
        online_hidden_truth_used=False, independent_test=False, persistent_certified=False,
        complete_async_timing_revalidated=False)
    save(row['source_row'], row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    definition, root = read(args.config), Path(args.output)
    fit = read(Path(args.fit)/'completed.json')
    assert fit['state'] == 'completed'
    assert sha(fit['checkpoint']) == fit['checkpoint_sha256']
    from .remainder_release_fit import arrays
    groups, a = arrays(args.data)
    indices = [i for i, g in enumerate(groups) if g['data_split'] == 'validation']
    fixed = []
    for choice in range(5):
        events = a['event'][indices]
        delta = a['utility'][indices, choice]-a['utility'][indices, 0]
        maps = [groups[i]['map_group'] for i in indices]
        per_map = [float(delta[[j for j, m in enumerate(maps) if m == map_id]].mean()) for map_id in sorted(set(maps))]
        fixed.append(dict(choice=choice, mean_map_paired_utility=sum(per_map)/len(per_map),
            contacts_added=int(((events[:,choice] == 1) & (events[:,0] != 1)).sum())))
    best_fixed = max(fixed, key=lambda r:(-r['contacts_added'], r['mean_map_paired_utility'], -r['choice']))['choice']
    methods = dict(passive_baseline=dict(choice=0, checkpoint=None),
        bounded_expiry=dict(choice=4, checkpoint=None),
        detected_release=dict(choice=0, checkpoint=None),
        progress_release=dict(choice=0, checkpoint=None),
        learned_release=dict(choice=0, checkpoint=fit['checkpoint']))
    if best_fixed not in [0,4]:
        methods['validation_fixed'] = dict(choice=best_fixed, checkpoint=None)
    root.mkdir(parents=True, exist_ok=False)
    save(root/'declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        methods=methods, validation_fixed_candidates=fixed, best_validation_fixed=best_fixed,
        checkpoint=fit['checkpoint'], checkpoint_sha256=fit['checkpoint_sha256'],
        nonlearning_rules=dict(detected_release='choose expiry at first eligible event only if lawful detected flag is true',
            progress_release='choose expiry only if its predicted terminal static route progress exceeds original feedback'),
        argv=[sys.executable, '-X', 'utf8', *sys.argv], evaluation_results_at_declaration=0,
        source_sha256={p:sha(p) for p in [__file__, 'src/local_goal/remainder_release.py',
            'src/local_goal/remainder_release_value.py']}, all_methods_common_passive_bookkeeping=True,
        physical_baseline_historical_parity='pilot_historical_parity.json', independent_test=False))
    tasks=[]
    for method, spec in methods.items():
        for profile in definition['evaluation_profiles']:
            for name in ['rows','traces','events']:
                (root/method/profile/name).mkdir(parents=True, exist_ok=True)
            tasks.extend((case, profile, method, spec['choice'], spec['checkpoint'], definition, str(root))
                for case in definition['evaluation_cases'])
    context = multiprocessing.get_context('spawn')
    lock = context.Lock()
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=warm_worker,
            initargs=(lock, str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *t) for t in tasks]):
            row = future.result()
            results.append(row)
            print({k:row[k] for k in ['method','case_id','profile','success','geometric_contact','timeout','remaining_scheduled']}, flush=True)
            save(root/'status.json', dict(state='running', completed=len(results), expected=len(tasks)))
    csv_write(root/'summary.csv', results)
    save(root/'completed.json', dict(state='completed', episodes=len(results),
        methods=list(methods), physical_intervals=sum(r['steps'] for r in results),
        value_checkpoint=fit['checkpoint'], new_sac_training_steps=0, actor_updates=0,
        independent_test=False, scientific_goal_achieved=False))
    save(root/'status.json', read(root/'completed.json'))
    print(read(root/'completed.json'), flush=True)


if __name__ == '__main__':
    main()
