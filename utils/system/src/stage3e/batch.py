"""Sequential variants; at most two executor/planner pairs in the shared server."""
import argparse,json,subprocess,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--methods',nargs='+',required=True);p.add_argument('--cases',nargs='+');a=p.parse_args()
    root=Path('results/stage3e_20261106'); phase=root/a.phase;phase.mkdir(exist_ok=False)
    jobs=[]
    for method in a.methods:
        cmd=[sys.executable,'tools/project_python.py','-m','src.stage3e.evaluate','--split','formal' if a.phase=='formal' else 'gate',
             '--output',str(phase/method),'--method',method,'--workers',str(a.workers)]
        if a.cases:cmd+=['--cases']+a.cases
        job=dict(method=method,started=time.time(),command=cmd)
        with (phase/f'{method}.log').open('w') as stream:
            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT);job['pid']=proc.pid
            code=proc.wait()
        job.update(returncode=code,finished=time.time());jobs.append(job)
        (phase/'progress.json').write_text(json.dumps(jobs,indent=2))
        if code:raise RuntimeError(f'{method} failed; inspect project log')
    (phase/'finished.json').write_text(json.dumps(dict(jobs=jobs,policy_updates=0,status='completed'),indent=2))
    print(json.dumps(dict(phase=a.phase,status='completed')),flush=True)

if __name__=='__main__':main()
