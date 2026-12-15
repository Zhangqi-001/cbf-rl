"""Reuse paired rollout machinery to validate the final-schedule hook."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
from pathlib import Path
import sys

from .common import read,save,sha
from .expanded_intervention_benchmark import warm_worker


def job(*args):
    from . import remainder_release_data as data
    from .final_fallback_release import FinalFallbackReleaseEnv
    data.RemainderReleaseEnv=FinalFallbackReleaseEnv
    return data.job(*args)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg,root=read(args.config),Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    save(root/'declaration.json',dict(argv=[sys.executable,'-X','utf8',*sys.argv],
        config=args.config,config_sha256=sha(args.config),new_training_updates=0,
        source_sha256={p:sha(p) for p in [__file__,'src/local_goal/final_fallback_release.py',
            'src/local_goal/final_fallback_clock.py','src/local_goal/remainder_release_data.py']},
        purpose='Validate actual fallback timing, no-op physics and applied inputs; no candidate model retuning',
        independent_test=False))
    context=multiprocessing.get_context('spawn')
    lock=context.Lock()
    results=[]
    with ProcessPoolExecutor(max_workers=1,mp_context=context,initializer=warm_worker,
            initargs=(lock,str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,c,profile,cfg,str(root))
                for c in cfg['data_cases'] for profile in cfg['data_profiles']]):
            r=future.result()
            results.append(r)
            print(r,flush=True)
    save(root/'completed.json',dict(state='completed',actual_reference_episodes=len(results),
        actual_continuation_rollouts=sum(r['actual_continuation_rollouts'] for r in results),
        actual_physical_intervals=sum(r['actual_intervals'] for r in results),
        maximum_noop_error=max(r['maximum_noop_error'] for r in results),new_training_updates=0,
        results=results,independent_test=False,goal_status='active'))
    print(read(root/'completed.json'),flush=True)


if __name__=='__main__':
    main()
