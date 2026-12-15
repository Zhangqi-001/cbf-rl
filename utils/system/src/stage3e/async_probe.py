"""Short wall-clock probe with the real nonblocking planner and original starts.

Separate from formal event-time scores. It checks process/control overlap,
not whole-episode safety or a hard real-time bound.
"""
import json, multiprocessing as mp, os, pickle, time
from pathlib import Path
import numpy as np
from .env import ExecutionEnv
from .planner import worker

ROOT=Path('results/stage3e_20261106')


def run(cfg,case,ticks=30):
    env=ExecutionEnv(cfg,'delay_aware_feedback_backup');obs,_=env.reset(options={'case_seed':case['seed']})
    context=mp.get_context('spawn');parent,child=context.Pipe()
    process=context.Process(target=worker,args=(child,cfg,case['seed']))
    process.start();child.close();assert parent.poll(120) and parent.recv()['ready']
    job=None;records=[];jobs=[];begin=time.perf_counter()
    sense=time.perf_counter();obs=env.observe();env.observe_ms=1000*(time.perf_counter()-sense)
    try:
        while env.tick<ticks:
            scheduled=begin+env.tick*cfg['dt'];remaining=scheduled-time.perf_counter()
            if remaining>0:time.sleep(remaining)
            tick=env.tick;now=time.perf_counter();receive_ms=0.
            if job is not None and parent.poll(0):
                received=time.perf_counter();result=pickle.loads(parent.recv_bytes())
                receive_ms=1000*(time.perf_counter()-received)
                result['ready_s']=time.perf_counter()-begin
                jobs.append(dict(observation_tick=job['tick'],apply_tick=job['apply_tick'],
                    send_wall_s=job['send_wall_s'],receive_wall_s=result['ready_s'],
                    worker_compute_ms=result['compute_ms'],receive_ms=receive_ms))
                env.pending=result;job=None
            outstanding=job is not None
            # If scheduling actually skips a cycle, the previous real input
            # continues; do not teleport plant time or apply a late command.
            late_ms=1000*(now-scheduled)
            skipped=late_ms>=cfg['dt']*1000
            if skipped:
                env.scheduled=None;u=env.current.copy()
                timing=dict(feedback_takeover=False,planner_accepted=False,executor_deadline_miss=True,
                    continuation_scope='wall_clock_skipped_tick_previous_input')
            else:
                u,timing=env.decide(obs)
                if time.perf_counter()>scheduled+cfg['dt']-cfg['sub_dt']:
                    env.scheduled['control']=u.copy();env.scheduled['scope']='actual_wall_deadline_hold'
                    env.scheduled['observation_tick']=env.current_observation_tick
                    timing['feedback_takeover']=False;timing['planner_accepted']=False
                    timing['executor_deadline_miss']=True
            submit_ms=0.;nonblocking_submit=False
            if not skipped and job is None and env.pending is None:
                packet=dict(tick=tick,apply_tick=tick+2,state=env.ego.copy(),
                    prefix=np.array([env.current,env.scheduled['control']]),observation=obs.copy(),
                    active=env.belief.active.copy(),detected_ever=bool(env.belief.detected_ever))
                sent=time.perf_counter();parent.send(packet);submit_ms=1000*(time.perf_counter()-sent)
                job=dict(tick=tick,apply_tick=tick+2,send_wall_s=sent-begin)
                nonblocking_submit=not parent.poll(0)
            if not skipped and time.perf_counter()>scheduled+cfg['dt']-cfg['sub_dt']:
                env.scheduled['control']=u.copy();env.scheduled['scope']='actual_wall_deadline_hold'
                env.scheduled['observation_tick']=env.current_observation_tick
                timing['feedback_takeover']=False;timing['planner_accepted']=False
                timing['executor_deadline_miss']=True
            executor_wall_ms=1000*(time.perf_counter()-now)+env.observe_ms
            period_end=begin+(tick+1)*cfg['dt'];remaining=period_end-time.perf_counter()
            if remaining>0:time.sleep(remaining)
            pending_at_advance=bool(job is not None and not parent.poll(0))
            state=env.ego.tolist();obs,out=env.advance(u)
            records.append(dict(tick=tick,t=tick*cfg['dt'],wall_start_s=now-begin,
                start_lateness_ms=late_ms,actual_executor_ms=executor_wall_ms,submit_ms=submit_ms,receive_ms=receive_ms,
                feedback_while_result_outstanding=bool(outstanding and timing['feedback_takeover']),
                advance_while_result_outstanding=pending_at_advance,
                planner_inflight_after_nonblocking_send=nonblocking_submit,
                skipped_tick=skipped,state=state,state_after=env.ego.tolist(),action=u.tolist(),
                success=out['success'],collision_flag=out['collision'],timing=timing))
            if out['success'] or out['collision']:break
        remaining=begin+env.tick*cfg['dt']-time.perf_counter()
        if remaining>0:time.sleep(remaining)
        wall_elapsed=time.perf_counter()-begin
    finally:
        if job is not None:
            assert parent.poll(120),'Outstanding actual planner did not return'
            result=pickle.loads(parent.recv_bytes())
            jobs.append(dict(observation_tick=job['tick'],apply_tick=job['apply_tick'],
                send_wall_s=job['send_wall_s'],receive_wall_s=time.perf_counter()-begin,
                worker_compute_ms=result['compute_ms'],post_horizon_discard=True))
        parent.send(None);process.join(10);parent.close();assert not process.is_alive()
    return dict(case_id=case['id'],seed=case['seed'],original_start=records[0]['state'],
        executor_pid=os.getpid(),planner_pid=process.pid,wall_s=wall_elapsed,sim_s=env.tick*cfg['dt'],
        completed_ticks=len(records),overlapping_feedback_ticks=sum(r['feedback_while_result_outstanding'] for r in records),
        overlapping_advance_ticks=sum(r['advance_while_result_outstanding'] for r in records),
        nonblocking_submissions=sum(r['planner_inflight_after_nonblocking_send'] for r in records),
        skipped_ticks=sum(r['skipped_tick'] for r in records),records=records,jobs=jobs)


def main():
    assert (ROOT/'formal/finished.json').exists(),'Do not compete with formal runs'
    os.nice(10)
    cfg=json.loads(Path('configs/stage3e.json').read_text())
    cases=[next(c for c in cfg['formal_cases'] if c['id']==i) for i in ['static_4','fresh_500008_1','new3c_510006_0']]
    results=[run(cfg,c) for c in cases]
    result=dict(mode='wall-clock paced original-start 3-second process overlap probe with actual fixed-SAC planner',
        counts_in_formal=False,full_episode_safety_validation=False,policy_updates=0,results=results)
    assert sum(r['nonblocking_submissions'] for r in results)>0
    (ROOT/'actual_async_process_probe.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='results'}))
    print(json.dumps([{k:v for k,v in r.items() if k not in ['records','jobs']} for r in results]))


if __name__=='__main__':main()
