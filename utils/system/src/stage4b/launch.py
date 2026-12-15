"""Detach authorized jobs with project-local logs and exact entrypoint receipts."""
import argparse,os,signal,subprocess,sys
from pathlib import Path
from .common import ROOT,read,save

def main():
    p=argparse.ArgumentParser();p.add_argument('job',choices=['plain','pipeline','pipeline_local']);a=p.parse_args()
    if a.job=='pipeline_local':
        assert (ROOT/'local_cpu_evaluation.json').exists()
        assert read(ROOT/'pipeline_status.json')['status']=='waiting_plain_training'
        old=read(ROOT/'pipeline_started.json')['pid'];proc=Path('/proc')/str(old)
        assert proc.joinpath('cwd').resolve()==Path.cwd()
        assert 'src.stage4b.pipeline' in proc.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
        os.kill(old,signal.SIGTERM)
        save(ROOT/'evaluation_offload_switch.json',dict(old_orchestrator_pid=old,
            learner_interrupted=False,scope='Only idle project orchestration changed; all controlled CPU evaluations run locally'))
    if a.job=='plain':
        args=['-m','src.stage4b.train','--variant','plain_sac_matched','--steps','400000','--workers','8','--output',str(ROOT/'models/plain_sac_matched')]
        assert not (ROOT/'models/plain_sac_matched').exists()
    else:args=['-m','src.stage4b.pipeline']
    cmd=[sys.executable,'-u','tools/project_python.py']+args
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (ROOT/f'{a.job}.log').open('xb') as stream:
        proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    receipt=dict(pid=proc.pid,command=cmd,root=str(Path.cwd()),log=str(ROOT/f'{a.job}.log'))
    save(ROOT/f'{a.job}_launch.json',receipt);print(receipt)
if __name__=='__main__':main()
