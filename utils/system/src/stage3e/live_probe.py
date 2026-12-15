"""Short wall-clock process-isolation probe, separate from the 88-case scores."""
import json,multiprocessing as mp,os,time
from pathlib import Path
import numpy as np
from .env import ExecutionEnv
from .execution import feedback


def busy(connection):
    connection.send(dict(pid=os.getpid(),ready=True))
    connection.recv()
    start=time.perf_counter(); count=0; value=.1
    while time.perf_counter()-start<1.0:
        value=(value*1.000001+.001)%1.; count+=1
    connection.send(dict(elapsed_s=time.perf_counter()-start,iterations=count))


def main():
    cfg=json.loads(Path('configs/stage3e.json').read_text())
    env=ExecutionEnv(cfg,'delay_aware_feedback_backup');obs,_=env.reset(options={'case_seed':1224})
    warm=time.perf_counter();feedback(env.safety,env.ego,np.zeros(2),env.belief);warm_ms=1000*(time.perf_counter()-warm)
    parent,child=mp.get_context('spawn').Pipe()
    process=mp.get_context('spawn').Process(target=busy,args=(child,));process.start();child.close();identity=parent.recv()
    parent.send(True);begin=time.perf_counter();scheduled=np.zeros(2);records=[]
    for i in range(10):
        scheduled_start=begin+i*.1; wait=scheduled_start-time.perf_counter()
        if wait>0:time.sleep(wait)
        start=time.perf_counter();current=scheduled.copy()
        f=feedback(env.safety,env.ego,current,env.belief)
        work_ms=env.observe_ms+1000*(time.perf_counter()-start)
        scheduled=f['control'].copy() if work_ms<=80. else current.copy()
        _,out=env.advance(current)
        records.append(dict(tick=i,wall_start_lateness_ms=1000*(start-scheduled_start),
            sensor_and_feedback_ms=work_ms,worker_alive=process.is_alive(),
            scope=f['scope'],state=env.ego.tolist(),collision=out['collision']))
    heavy=parent.recv();process.join(10);parent.close();assert not process.is_alive()
    result=dict(probe='wall-clock paced executor alongside independent 1s CPU-spin process; no policy training',
        seed=1224,executor_pid=os.getpid(),heavy_pid=identity['pid'],warmup_feedback_ms=warm_ms,heavy=heavy,
        continued_feedback_ticks_during_heavy=sum(r['worker_alive'] for r in records),
        physical_simulation_s=env.tick*.1,records=records,counts_in_formal=False)
    assert identity['pid']!=os.getpid() and result['continued_feedback_ticks_during_heavy']>0
    Path('results/stage3e_20261106/process_isolation_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=='__main__':main()
