"""Reuse released local CPU capacity without changing a frozen evaluation.

Only declared benchmark processes in this workspace can be signaled. Completed
rows and traces are hashed before each pool restart; partial rows are retained.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from .common import ROOT, read, save, sha
from .continue_evaluation import wait_receipt


def benchmark(folder):
    found=[]
    for process in psutil.process_iter(['pid','cmdline']):
        try:
            command=process.info['cmdline'] or []
            if '-m' not in command or command[command.index('-m')+1]!='src.local_goal.benchmark':continue
            if '--output' not in command or Path(command[command.index('--output')+1]).resolve()!=folder.resolve():continue
            if Path(process.cwd()).resolve()!=Path.cwd().resolve():continue
            found.append(process)
        except (psutil.NoSuchProcess,psutil.AccessDenied,ValueError,IndexError):continue
    assert len(found)<=1, [p.pid for p in found]
    return found[0] if found else None


def identity(process):
    assert Path(process.cwd()).resolve()==Path.cwd().resolve()
    return dict(pid=process.pid,created_at=process.create_time(),command=process.cmdline())


def resource_gate(increase):
    free=psutil.virtual_memory().available/2**30
    result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
        text=True,capture_output=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    gpu_free=int(result.stdout.strip().splitlines()[0])
    return dict(available_memory_gb=free,gpu_free_mib=gpu_free,
        sufficient=free>=increase*1.2+4 and gpu_free>=increase*420+1000)


def retain_interrupted_outputs(folder, complete_keys, record_dir):
    interrupted=[]
    for profile in folder.iterdir():
        if not profile.is_dir():continue
        for sub,suffix in [('traces','.jsonl.gz'),('events','.json'),('policy_inputs','.npz')]:
            for path in sorted((profile/sub).glob('*'+suffix)):
                if (profile.name,path.name[:-len(suffix)]) in complete_keys:continue
                target=(record_dir/'partial_outputs'/path.relative_to(folder)).resolve()
                target.relative_to(record_dir.resolve())
                target.parent.mkdir(parents=True,exist_ok=True)
                assert not target.exists()
                record=dict(source=path.as_posix(),file=target.as_posix(),sha256=sha(path))
                path.rename(target);interrupted.append(record)
    return interrupted


def resize(folder, workers, fast_workers, record_dir):
    if (folder/'completed.json').exists():return dict(skipped='grid already complete')
    process=benchmark(folder)
    assert process is not None, 'No declared benchmark to resize'
    command=process.cmdline()
    old_workers=int(command[command.index('--workers')+1])
    gate=resource_gate(workers-old_workers)
    if not gate['sufficient']:return dict(skipped='retain current pool; insufficient free resources',resources=gate)
    children=[p for p in process.children(recursive=True) if p.name().lower()=='python.exe']
    assert len(children)==old_workers, (len(children),old_workers)
    old=[identity(p) for p in [process,*children]]
    # Stop only this benchmark pool. In-flight simulations without final rows
    # are rerun; all complete records remain immutable.
    process.terminate()
    for child in children:child.terminate()
    _,alive=psutil.wait_procs([process,*children],timeout=10)
    assert not alive, [p.pid for p in alive]
    retained=[];partials=[];complete_keys=set()
    for path in sorted(folder.glob('*/rows/*.json')):
        try:
            row=read(path);trace=Path(row['trace'])
            assert trace.exists() and trace.stat().st_size
        except (ValueError,KeyError,AssertionError):
            target=(record_dir/'partial_rows'/path.relative_to(folder)).resolve()
            target.relative_to(record_dir.resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            assert not target.exists()
            path.rename(target);partials.append(target.as_posix())
            continue
        retained.append(dict(file=path.as_posix(),sha256=sha(path),trace=trace.as_posix(),trace_sha256=sha(trace)))
        complete_keys.add((path.parent.parent.name,path.stem))
    # A worker can be interrupted after writing a trace/event but before its
    # final row. Retain those artifacts before the resumed episode reuses its ID.
    interrupted=retain_interrupted_outputs(folder,complete_keys,record_dir)
    save(record_dir/'retained_rows.json',retained)
    save(record_dir/'interrupted_outputs.json',interrupted)
    for flag,value in [('--workers',workers),('--cpu-offset',16),('--cpu-count',16)]:
        command[command.index(flag)+1]=str(value)
    with (record_dir/'stdout.log').open('w',encoding='utf-8') as out, (record_dir/'stderr.log').open('w',encoding='utf-8') as err:
        new=subprocess.Popen(command,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    parent=psutil.Process(new.pid)
    parent.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    deadline=time.monotonic()+30
    while True:
        pool=[p for p in parent.children() if p.name().lower()=='python.exe']
        if len(pool)==workers:break
        assert parent.is_running(), 'Resumed benchmark exited during startup'
        assert time.monotonic()<deadline, 'Resumed worker startup exceeded 30 s'
        time.sleep(.2)
    affinities=[]
    for i,child in enumerate(sorted(pool,key=lambda p:(p.create_time(),p.pid))):
        identity(child)
        cpus=list(range(16)) if i<fast_workers else list(range(16,32))
        child.cpu_affinity(cpus)
        affinities.append(dict(pid=child.pid,cpus=cpus))
    record=dict(previous=old,new_pid=new.pid,new_command=command,workers=workers,
        completed_rows_preserved=len(retained),retained_manifest_sha256=sha(record_dir/'retained_rows.json'),
        partial_rows_retained=partials,interrupted_outputs_retained=interrupted,
        resources=gate,worker_affinities=affinities,
        policy_or_clock_or_safety_changed=False,other_project_processes_modified=False,
        definition_sha256=sha(folder/'definition.json'))
    save(record_dir/'receipt.json',record)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume-waiting',action='store_true')
    args=parser.parse_args()
    layers=ROOT/'evaluation/independent_execution_layers'
    assert args.output.resolve()==layers.resolve()
    assert psutil.cpu_count()==32
    folder=ROOT/'evaluation_runtime/automatic_rebalance_20261108'
    if args.resume_waiting:
        state=read(folder/'status.json')
        assert state['status']=='waiting_for_seed_shard0' and not state['phases']
        source=folder/f'source_reload_{sha(__file__)[:12]}.py'
        assert not source.exists()
        shutil.copy2(__file__,source)
        state.update(pid=psutil.Process().pid,reloaded_at=datetime.now(timezone.utc).isoformat(),
            reloaded_source_sha256=sha(__file__))
    else:
        folder.mkdir(parents=True,exist_ok=False)
        shutil.copy2(__file__,folder/'source.py')
        state=dict(pid=psutil.Process().pid,status='waiting_for_seed_shard0',phases=[],
            created_at=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__))
    save(folder/'status.json',state)
    wait_receipt(ROOT/'evaluation/independent_final_seeds_part0','completed.json')
    remaining=ROOT/'evaluation/independent_final_seeds_part1'
    process=benchmark(remaining)
    if process is not None:
        moved=[]
        for p in [process,*[c for c in process.children() if c.name().lower()=='python.exe']]:
            who=identity(p);who['original_affinity']=p.cpu_affinity()
            p.cpu_affinity(list(range(16)));who['new_affinity']=p.cpu_affinity();moved.append(who)
        state['remaining_seed_affinity']=moved
    phase=folder/'after_shard0';phase.mkdir()
    state['phases'].append(resize(layers,16,0,phase))
    state['status']='waiting_for_seed_shard1';save(folder/'status.json',state)
    wait_receipt(remaining,'completed.json')
    phase=folder/'after_shard1';phase.mkdir()
    state['phases'].append(resize(layers,24,8,phase))
    state.update(status='completed',completed_at=datetime.now(timezone.utc).isoformat())
    save(folder/'status.json',state)
    print(dict(resource_rebalance_complete=True,experiments_unchanged=True),flush=True)


if __name__=='__main__':main()
