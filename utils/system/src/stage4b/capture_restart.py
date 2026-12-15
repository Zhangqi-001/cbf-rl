"""Preserve early eager development; restart both matched learners identically."""
import os,signal,time,shutil
from pathlib import Path
from .common import ROOT,read,save

def owned(pid,fragment):
    try:
        p=Path('/proc')/str(pid)
        return p.joinpath('cwd').resolve()==Path.cwd() and fragment in p.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
    except OSError:return False

def main():
    assert read(ROOT/'gpu_graph_parity.json')['qcrac']['passed']
    folder=ROOT/'models/plain_sac_matched';state=read(folder/'status.json');pid=state['pid']
    pipe=read(ROOT/'pipeline_started.json')['pid']
    assert owned(pid,'src.stage4b.train') and state['physical_steps']<100000
    assert not (ROOT/'models/plain_sac_matched_eager_development').exists()
    source=ROOT/'source_before_cuda_capture';source.mkdir()
    for name in ['train.py','pipeline.py']:shutil.copy2(Path('src/stage4b')/name,source/name)
    if owned(pipe,'src.stage4b.pipeline'):os.kill(pipe,signal.SIGTERM)
    children=[]
    for child in state['worker_pids']:
        if owned(child,'multiprocessing.spawn'):
            assert int(Path(f'/proc/{child}/stat').read_text().split()[3])==pid
            children.append(child)
    os.kill(pid,signal.SIGINT)
    for child in children:
        if owned(child,'multiprocessing.spawn'):os.kill(child,signal.SIGINT)
    deadline=time.monotonic()+40
    while time.monotonic()<deadline and (owned(pid,'src.stage4b.train') or any(owned(p,'multiprocessing.spawn') for p in children)):
        time.sleep(.25)
    assert not owned(pid,'src.stage4b.train') and not any(owned(p,'multiprocessing.spawn') for p in children)
    actual=read(folder/'status.json')
    folder.rename(ROOT/'models/plain_sac_matched_eager_development')
    (ROOT/'plain.log').rename(ROOT/'plain_eager_development.log')
    (ROOT/'pipeline.log').rename(ROOT/'pipeline_before_capture.log')
    save(ROOT/'cuda_capture_restart.json',dict(reason='measured small-kernel synchronization and launch overhead',
        numerical_parity=read(ROOT/'gpu_graph_parity.json'),benchmark=read(ROOT/'gpu_step_benchmark.json'),
        archived_progress=actual,prior_status=state,parent_pid=pid,collectors=children,old_pipeline_pid=pipe,
        scope='only own early development; both formal groups start again from the same original model'))
    print(dict(preserved_development=actual,ready_for_capture_training=True),flush=True)

if __name__=='__main__':main()
