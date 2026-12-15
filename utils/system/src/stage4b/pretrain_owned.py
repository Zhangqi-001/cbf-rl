"""Run the scheduled value fits sequentially while only our SAC learner pauses."""
import os,signal,subprocess,sys
from pathlib import Path
from .common import ROOT,read,save

def main():
    state=read(ROOT/'models/plain_sac_matched/status.json');pid=state['pid'];proc=Path('/proc')/str(pid)
    assert proc.joinpath('cwd').resolve()==Path.cwd()
    command=proc.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'src.stage4b.train' in command and 'plain_sac_matched' in command
    assert read(ROOT/'pipeline_status.json')['status']=='waiting_plain_training'
    os.kill(pid,signal.SIGSTOP)
    try:
        for name,flags in [('recourse',[]),('recourse_no_queue',['--no-queue'])]:
            assert not (ROOT/'models'/name).exists()
            with (ROOT/f'{name}_pretrain.log').open('xb') as log:
                subprocess.run([sys.executable,'-u','tools/project_python.py','-m','src.stage4b.pretrain',
                    '--output',str(ROOT/'models'/name)]+flags,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    finally:os.kill(pid,signal.SIGCONT)
    save(ROOT/'early_value_pretrain.json',dict(paused_only_own_pid=pid,concurrent_active_gpu_learners=1,
        reason='fit immutable labels before the long SAC collection completes; original pipeline skips completed receipts'))
    print('Both scheduled value fits completed; own SAC resumed',flush=True)

if __name__=='__main__':main()
