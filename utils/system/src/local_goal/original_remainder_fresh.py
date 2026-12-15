"""New declared development layouts under both frozen execution variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

from .common import read, save, sha, csv_write
from .static_braking_benchmark import episode as static_episode
from .original_remainder_benchmark import episode as remainder_episode
from .expanded_intervention_benchmark import warm_worker


def job(case, method, profile, definition, config_path, output):
    folder=Path(output)/'new_development'/method/profile
    for sub in ['rows','traces','events']:
        (folder/sub).mkdir(parents=True,exist_ok=True)
    if method=='static_guard':
        return static_episode(case,'new_development',profile,config_path,folder)
    return remainder_episode(case,'new_development',profile,definition,folder)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    definition,out=read(args.config),Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    assert sha(definition['base_config'])==definition['base_config_sha256']
    tasks=[(case,method,profile,definition,args.config,str(out))
        for case in definition['evaluation_cases'] for profile in definition['evaluation_profiles']
        for method in definition['evaluation_methods']]
    save(out/'definition.json',dict(config=args.config,config_sha256=sha(args.config),
        episodes=len(tasks),source_sha256=sha(__file__),independent_test=False,
        new_training_updates=0,configuration_frozen_before_outcomes=True))
    context=multiprocessing.get_context('spawn')
    lock=context.Lock()
    results=[]
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context,initializer=warm_worker,
        initargs=(lock,str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,*task) for task in tasks]):
            row=future.result()
            results.append(row)
            print({k:row[k] for k in ['case_id','profile','method','success','geometric_contact','timeout']},flush=True)
            save(out/'status.json',dict(state='running',completed=len(results),expected=len(tasks),
                physical_intervals=sum(r['steps'] for r in results)))
    result=dict(state='completed',episodes=len(results),physical_intervals=sum(r['steps'] for r in results),
        new_training_updates=0,independent_test=False,wall_s=time.perf_counter()-began)
    csv_write(out/'summary.csv',results)
    save(out/'completed.json',result)
    save(out/'status.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
