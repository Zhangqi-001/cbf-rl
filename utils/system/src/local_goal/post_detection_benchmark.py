"""Run the single detection-scope adjustment on old and new declared layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
from pathlib import Path
import time

from .common import read,save,sha,csv_write
from .post_detection_remainder import PostDetectionRemainderEnv
from .expanded_intervention_benchmark import warm_worker


def job(case,cohort,profile,definition,folder):
    from . import original_remainder_benchmark as evaluation
    evaluation.OriginalBackupRemainderEnv=PostDetectionRemainderEnv
    folder=Path(folder)
    for sub in ['rows','traces','events']:
        (folder/sub).mkdir(parents=True,exist_ok=True)
    row=evaluation.episode(case,cohort,profile,definition,folder)
    row['method']='post_detection_remainder'
    save(row['source_row'],row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--root',required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    definition,root=read(args.config),Path(args.root)
    declaration=read(root/'post_detection_declaration.json')
    assert sha(args.config)==declaration['config_sha256']
    assert all(sha(p)==h for p,h in declaration['source_sha256'].items())
    tasks=[]
    for cohort in ['fresh','prior_development','key','new_development']:
        folder_root=root/('post_detection_fresh_v1' if cohort=='new_development' else 'post_detection_evaluation_v1')
        for profile in definition['evaluation_profiles']:
            folder=folder_root/cohort/'post_detection_remainder'/profile
            for case in definition['cohorts'][cohort]:
                tasks.append((case,cohort,profile,definition,str(folder)))
    assert len(tasks)==208
    context=multiprocessing.get_context('spawn')
    lock=context.Lock()
    results=[]
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context,initializer=warm_worker,
        initargs=(lock,str(root/'post_detection_worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,*t) for t in tasks]):
            row=future.result()
            results.append(row)
            print({k:row[k] for k in ['case_id','profile','cohort','success','geometric_contact','timeout',
                'remainder_scheduled']},flush=True)
            save(root/'post_detection_status.json',dict(state='running',completed=len(results),
                expected=len(tasks),physical_intervals=sum(r['steps'] for r in results)))
    for name,subset in [('post_detection_evaluation_v1',[r for r in results if r['cohort']!='new_development']),
        ('post_detection_fresh_v1',[r for r in results if r['cohort']=='new_development'])]:
        out=root/name
        csv_write(out/'summary.csv',subset)
        save(out/'completed.json',dict(state='completed',episodes=len(subset),
            physical_intervals=sum(r['steps'] for r in subset),new_training_updates=0,independent_test=False))
    result=dict(state='completed',episodes=len(results),physical_intervals=sum(r['steps'] for r in results),
        new_training_updates=0,independent_test=False,wall_s=time.perf_counter()-began)
    save(root/'post_detection_status.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
