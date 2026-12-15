"""Exactly one active GPU learner; matched original-budget sequential variants."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    root=Path('results/stage4a_20261106');jobs=[]
    cfg=json.loads(Path('configs/stage4a.json').read_text())
    training=root/cfg.get('training_run_subdir','')
    training.mkdir(parents=True,exist_ok=True)
    for variant in ['plain_sac_finetune','recovery_guided_sac']:
        command=[sys.executable,'tools/project_python.py','-m',cfg.get('training_module','src.stage4a.train'),
            '--variant',variant,'--output',str(training/variant),'--workers',str(a.workers)]
        job=dict(variant=variant,command=command,started=time.time())
        with (training/f'{variant}.log').open('x') as stream:
            proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
            job['pid']=proc.pid;jobs.append(job)
            (training/'training_jobs.json').write_text(json.dumps(jobs,indent=2))
            code=proc.wait()
        job.update(returncode=code,finished=time.time())
        (training/'training_jobs.json').write_text(json.dumps(jobs,indent=2))
        if code:raise RuntimeError(f'{variant} failed; inspect its project log')
    (root/'training_finished.json').write_text(json.dumps(dict(jobs=jobs,completed=True),indent=2))
    evaluation_jobs=[]
    for split in ['formal','fresh']:
        for method in ['frozen_sac','plain_sac_finetune','recovery_guided_sac','nonlearning_reference']:
            command=[sys.executable,'tools/project_python.py','-m','src.stage4a.evaluate',
                '--split',split,'--method',method,'--output',str(root/'evaluation'/split/method),'--workers','4']
            entry=dict(split=split,method=method,command=command,started=time.time())
            log=root/f'eval_{split}_{method}.log'
            with log.open('x') as stream:
                proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
                entry['pid']=proc.pid;evaluation_jobs.append(entry)
                (root/'evaluation_jobs.json').write_text(json.dumps(evaluation_jobs,indent=2))
                code=proc.wait()
            entry.update(returncode=code,finished=time.time())
            (root/'evaluation_jobs.json').write_text(json.dumps(evaluation_jobs,indent=2))
            if code:raise RuntimeError(f'{split}/{method} evaluation failed')
    (root/'evaluation_finished.json').write_text(json.dumps(dict(jobs=evaluation_jobs,completed=True),indent=2))


if __name__=='__main__':main()
