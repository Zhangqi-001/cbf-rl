"""Preserve the early development run before applying matched loop efficiency fixes."""
import os,signal,time,shutil
from pathlib import Path
from .common import ROOT,read,save

def owned(pid,parent=False):
    try:
        p=Path('/proc')/str(pid)
        if p.joinpath('cwd').resolve()!=Path.cwd():return False
        command=p.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
        if parent:return 'src.stage4b.train' in command and 'plain_sac_matched' in command
        return 'multiprocessing.spawn' in command
    except (OSError,FileNotFoundError):return False

def main():
    folder=ROOT/'models/plain_sac_matched';state=read(folder/'status.json');pid=state['pid']
    assert state['status']=='running' and owned(pid,True)
    assert not (ROOT/'models/plain_sac_matched_sync_development').exists()
    own_children=[]
    for child in state['worker_pids']:
        if owned(child):
            fields=Path(f'/proc/{child}/stat').read_text().split()
            assert int(fields[3])==pid
            own_children.append(child)
    before=ROOT/'source_on_disk_before_optimization';before.mkdir()
    shutil.copy2('src/stage4b/train.py',before/'train.py')
    save(ROOT/'optimization_restart.json',dict(reason='remove per-update scalar synchronization and batch worker inference',
        prior_progress=state,parent_pid=pid,collector_pids=own_children,
        scope='own early development only; restart both formal variants from the common original actor',
        source_snapshot='on-disk before optimization, includes later nonbehavioral metadata additions'))
    os.kill(pid,signal.SIGINT)
    for child in own_children:
        if owned(child):os.kill(child,signal.SIGINT)
    until=time.monotonic()+40
    while time.monotonic()<until and (owned(pid,True) or any(owned(p) for p in own_children)):time.sleep(.5)
    assert not owned(pid,True) and not any(owned(p) for p in own_children),'Own processes still exiting; inspect before retry'
    folder.rename(ROOT/'models/plain_sac_matched_sync_development')
    (ROOT/'plain.log').rename(ROOT/'plain_sync_development.log')
    print('Preserved development run; exact project-owned processes exited. Ready for matched optimized formal run.')
if __name__=='__main__':main()
