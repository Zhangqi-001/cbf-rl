"""Balanced method ordering and bounded CPU evaluation, never a learner."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import threading
import time
from src.stage3a.analyze import csv_write
from .common import ROOT,CONFIG,METHODS,PROFILES,read,save,sha,runtime_setup,resource_snapshot
from .evaluate import controlled_episode,wall_episode


def initialize(cores,workers):
    slot=(mp.current_process()._identity[-1]-1)%workers
    pair=cores[2*slot:2*slot+2]
    runtime_setup(pair)


def watch(path,stop):
    with path.open('x',encoding='utf-8') as stream:
        while True:
            stream.write(json.dumps(resource_snapshot())+'\n');stream.flush()
            if stop.wait(15):break


def execute(job):
    case,method,profile,output,intervention=job
    if profile=='actual_wall_clock':return wall_episode(case,method,output)
    return controlled_episode(case,method,profile,output,intervention)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['controlled','wall','diagnostic'],required=True)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args();runtime_setup()
    assert read(ROOT/'verification_checks.json')['all_passed']
    cfg=read(CONFIG);available=sorted(os.sched_getaffinity(0));cores=available[-min(8,len(available)):]
    snapshot=resource_snapshot();workers=min(a.workers,max(1,len(cores)//2))
    quota=snapshot.get('cpu_quota','max 100000').split()
    quota_cores=float(quota[0])/float(quota[1]) if quota[0]!='max' else len(available)
    # Scheduling depends only on external load, never on any method outcome.
    if snapshot['load_average'][0]>.9*quota_cores:workers=min(workers,2)
    phase=ROOT/a.phase;phase.mkdir(exist_ok=False);jobs=[]
    cases=cfg['cases'] if a.phase!='wall' else [c for c in cfg['cases'] if c['id'] in cfg['wall_case_ids']]
    profiles=list(PROFILES) if a.phase=='controlled' else ['actual_wall_clock'] if a.phase=='wall' else list(PROFILES)
    for profile in profiles:
        if a.phase=='diagnostic':
            cases=[c for c in cfg['cases'] if c['id'] in cfg['diagnostic_anchors']]
        for index,case in enumerate(cases):
            ordered=METHODS[index%5:]+METHODS[:index%5]
            variants=[(m,None,m) for m in ordered]
            if a.phase=='diagnostic':
                tick=cfg['diagnostic_anchors'][case['id']]
                variants=[('recovery_guided_sac',dict(start_tick=tick,end_tick=tick+cfg['diagnostic_ticks'],request=action),name)
                    for name,action in [('unmodified',None),('left',[.2,.6]),('right',[.2,-.6]),('wait',[-1.,0.])]]
                variants[0]=('recovery_guided_sac',None,'unmodified')
            for method,intervention,label in variants:
                out=phase/profile/label
                for sub in ['rows','traces','events']:(out/sub).mkdir(parents=True,exist_ok=True)
                jobs.append((case,method,profile,str(out),intervention))
    source=[x for x in Path('src/stage4a_verification').glob('*.py')]
    (phase/'source').mkdir()
    for file in source:shutil.copy2(file,phase/'source'/file.name)
    save(phase/'provenance.json',dict(command=os.sys.argv,phase=a.phase,workers=workers,cpu_affinity_pool=cores,
        cpu_nice=os.getpriority(os.PRIO_PROCESS,0),thread_environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES']},
        resource_at_start=snapshot,worker_adjustment='Cap at 2 when load average exceeds 90 percent of cgroup CPU quota.',
        source_sha256={str(f):sha(f) for f in source},base_config_sha256=sha('configs/stage4a.json'),
        checkpoints=cfg['checkpoints'],policy_updates=0,method_order='Case-wise cyclic Latin order, identical for each delay profile.'))
    save(phase/'job_order.json',[dict(case_id=c['id'],method=m,profile=p,output=o,intervention=v) for c,m,p,o,v in jobs])
    stop=threading.Event();thread=threading.Thread(target=watch,args=(phase/'resources.jsonl',stop),daemon=True);thread.start()
    rows=[];started=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(cores,workers)) as pool:
            futures={pool.submit(execute,job):job for job in jobs}
            for future in as_completed(futures):
                job=futures[future];row=future.result();rows.append(row)
                save(Path(job[3])/'rows'/f'{row["case_id"]}_{row["method"]}.json',row)
                # Avoid embedding large resource snapshots in the row CSV.
                compact=[{k:v for k,v in r.items() if k not in ['resource_before','resource_after']} for r in rows]
                keys=list(dict.fromkeys(k for r in compact for k in r))
                csv_write(phase/'summary.csv',[{k:r.get(k) for k in keys} for r in compact])
                print(json.dumps(dict(phase=a.phase,done=len(rows),total=len(jobs),profile=row['profile'],case=row['case_id'],
                    method=row['method'],success=row['success'],contact=row['geometric_contact'],steps=row['steps'])),flush=True)
    finally:
        stop.set();thread.join(timeout=20)
    assert len(rows)==len(jobs)
    save(phase/'finished.json',dict(episodes=len(rows),wall_s=time.perf_counter()-started,workers=workers,policy_updates=0))


if __name__=='__main__':main()
