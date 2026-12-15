"""Briefly pause only the verified learner while timing launch overhead."""
import argparse,os,signal,subprocess,sys
from pathlib import Path
from .common import ROOT,read

def main():
    p=argparse.ArgumentParser();p.add_argument('--parity',action='store_true');p.add_argument('--transport',action='store_true');a=p.parse_args()
    state=read(ROOT/'models/plain_sac_matched/status.json');pid=state['pid']
    proc=Path('/proc')/str(pid)
    assert proc.joinpath('cwd').resolve()==Path.cwd()
    cmd=proc.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'src.stage4b.train' in cmd and 'plain_sac_matched' in cmd
    os.kill(pid,signal.SIGSTOP)
    try:
        module='src.stage4b.transport' if a.transport else 'src.stage4b.gpu_parity' if a.parity else 'src.stage4b.gpu_step'
        result=subprocess.run([sys.executable,'tools/project_python.py','-m',module],timeout=100)
    finally:
        os.kill(pid,signal.SIGCONT)
    raise SystemExit(result.returncode)

if __name__=='__main__':main()
