"""Gated, frozen full-start comparison on predeclared development maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from time import perf_counter

from .common import read, save, sha, csv_write
from .conditional_fallback import ConditionalFallbackEnv
from .expanded_intervention_benchmark import warm_worker
from .queue_application_check import verify_application
from .route_option_analysis import raw_trace


def job(case, profile, method, checkpoint, definition, output):
    from . import benchmark
    captured = []
    selector = None
    if checkpoint:
        from .conditional_fallback_value import ArraySelector
        selector = ArraySelector(checkpoint)
    elif method == 'detected_release':
        selector = lambda x,d: 4 if d[0,24]>.5 else 0

    class Env(ConditionalFallbackEnv):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.conditional_selector = selector

        def close(self):
            captured.append((self.choice_event,self.conditional_event))
            return super().close()

    benchmark.LocalEnv = Env
    folder = Path(output)/method/profile
    base = read(definition['base_config'])
    row = benchmark.episode(case,'frozen_sac',None,profile,folder,base,exact_cache=True)
    assert len(captured) == 1
    records = raw_trace(row)
    remaining = [r for r in records if r['timing']['remaining_window_valid']]
    for r in remaining:
        t = r['timing']
        assert t['original_backup_remainder']['check']['valid']
        assert not t['selected_finite'] and not t['planner_accepted'] and not t['executor_deadline_miss']
    row.update(method=method, release_choice=captured[0][0], conditional_event=captured[0][1],
        remaining_scheduled=len(remaining), application_check=verify_application(records,base),
        source_row=str(folder/'rows'/f'{case["id"]}_frozen_sac.json'),
        value_checkpoint=checkpoint, value_checkpoint_sha256=sha(checkpoint) if checkpoint else None,
        value_predictions=selector.last_details if checkpoint else None,
        independent_test=False, new_full_start_episode=True, persistent_certified=False,
        complete_async_timing_revalidated=False, online_hidden_truth_used=False,
        trace_sha256=sha(row['trace']))
    save(row['source_row'],row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--fit',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    cfg,root = read(args.config),Path(args.output)
    fit = read(Path(args.fit)/'completed.json')
    assert fit['variants']['temporal_distribution']['evaluation_gate_passed'], 'Primary did not pass predeclared gate'
    root.mkdir(parents=True,exist_ok=False)
    methods = dict(passive_baseline=None,detected_release=None)
    methods.update({name:r['checkpoint'] for name,r in fit['variants'].items()})
    sources = [__file__,'src/local_goal/conditional_fallback.py','src/local_goal/conditional_fallback_value.py']
    save(root/'declaration.json',dict(config=args.config,config_sha256=sha(args.config),
        source_sha256={s:sha(s) for s in sources},methods=methods,
        model_sha256={name:sha(path) for name,path in methods.items() if path},
        independent_test=False,local_gpu_only=True,actor_updates=0,evaluation_results_at_declaration=0,
        overhead_enters_measured_synchronous_chain=True,
        behavioral_delay_clock_is_matched_exogenous_not_real_wall_clock=True))
    tasks = []
    for method,checkpoint in methods.items():
        for profile in cfg['evaluation_profiles']:
            for name in ['rows','traces','events']:
                (root/method/profile/name).mkdir(parents=True,exist_ok=True)
            tasks.extend((case,profile,method,checkpoint,cfg,str(root)) for case in cfg['evaluation_cases'])
    ctx = multiprocessing.get_context('spawn')
    lock = ctx.Lock()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx,
            initializer=warm_worker,initargs=(lock,str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,*t) for t in tasks]):
            r = future.result()
            results.append(r)
            print(dict(completed=len(results),expected=len(tasks),**{k:r[k] for k in
                ['method','case_id','profile','success','geometric_contact','timeout']}),flush=True)
            save(root/'status.json',dict(state='running',completed=len(results),expected=len(tasks)))
    csv_write(root/'summary.csv',results)
    counts = [dict(method=method,episodes=sum(r['method']==method for r in results),
        success=sum(r['success'] for r in results if r['method']==method),
        contact=sum(r['geometric_contact'] for r in results if r['method']==method),
        timeout=sum(r['timeout'] for r in results if r['method']==method)) for method in methods]
    save(root/'completed.json',dict(state='completed',episodes=len(results),methods=counts,
        actual_physical_intervals=sum(r['steps'] for r in results),new_actor_updates=0,
        new_sac_training_steps=0,independent_test=False,scientific_goal_achieved=False))
    save(root/'status.json',read(root/'completed.json'))
    print(read(root/'completed.json'),flush=True)


if __name__ == '__main__':
    main()
