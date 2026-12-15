"""Actual asynchronous inference, event reception before the dispatch cutoff.

The original WallEnv/ExecutionEnv still performs every safety and deadline
check. Waiting for IPC is charged to this cycle, and an overrun holds the
committed input. Worker completion and parent receipt are separate timestamps.
"""
import argparse,json,multiprocessing as mp,pickle,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.stage4a.env import LearningEnv
from src.stage4a.planner import Planner
from src.stage4a_verification.evaluate import AsyncPlanner,WallEnv,extra_metrics
from src.stage4a.evaluate import finish_row
from .common import ROOT,read,save,features,setup,csv_write
from .planner import DirectPlanner
from .evaluate import Policy

def service(connection,cfg,method):
    setup();policy=Policy(cfg,method)
    planner=DirectPlanner(cfg,SimpleNamespace(learning_variant=method),lambda p,s:policy(np.asarray(p['x'],np.float32)))
    connection.send(dict(ready=True))
    while True:
        packet=connection.recv()
        if packet is None:break
        if 'reset_seed' in packet:
            planner.reset(packet['reset_seed']);connection.send(dict(reset=True));continue
        start=time.perf_counter();result=planner.solve(packet)
        result.update(worker_started_s=start,worker_completed_s=time.perf_counter(),inference_components=policy.timing[-1])
        connection.send_bytes(pickle.dumps(result,protocol=5))
    connection.close()

class WallPlanner(AsyncPlanner):
    def __init__(self,cfg,owner,method):
        self.owner=owner;context=mp.get_context('spawn');self.connection,child=context.Pipe()
        self.process=context.Process(target=service,args=(child,cfg,method));self.process.start();child.close()
        assert self.connection.poll(120) and self.connection.recv()['ready']
        self.inflight=None;self.last_result=None;self.request=None;self.external_ms=0.
    def submit(self,packet,wall_start):
        packet=dict(packet,x=features(self.owner,packet));return super().submit(packet,wall_start)
    def receive(self,wall_start,wait=False,timeout=0.):
        if self.inflight is None or not self.connection.poll(120 if wait else timeout):return None
        began=time.perf_counter();result=pickle.loads(self.connection.recv_bytes());receipt=time.perf_counter()
        result['actual_receive_ms']=1000*(receipt-began);result['received_s']=receipt-wall_start
        result['ready_s']=result['worker_completed_s']-wall_start
        result['completion_to_receipt_ms']=1000*(receipt-result['worker_completed_s'])
        result['actual_roundtrip_ms']=1000*(receipt-wall_start-self.inflight['send_s'])
        result['roundtrip_ms']=result['actual_roundtrip_ms']
        result['ipc_and_scheduling_ms']=max(0.,result['actual_roundtrip_ms']-result['compute_ms'])
        self.inflight=None;self.last_result=result;return result

class EventWallEnv(WallEnv):
    def __init__(self,cfg,method):
        LearningEnv.__init__(self,cfg,method,training=False,policy=None)
        self.planner=WallPlanner(cfg,self,method)
        self.wall_started=None;self.wall_lateness_ms=0.;self.receive_ms=0.;self.skip_cycle=False;self.last_submit_ms=0.
        self.jobs=[];self.current_records=[]
    def receive_event(self,wait=False,timeout=0.):
        result=self.planner.receive(self.wall_started,wait,timeout)
        if result is None:return
        origin=result['observation_tick'];q=self.current_records[origin]['timing']
        comp=result['inference_components']
        q.update(policy_ms=result['policy_ms'],planner_compute_ms=result['compute_ms'],
            planner_roundtrip_ms=result['actual_roundtrip_ms'],ipc_ms=result['ipc_and_scheduling_ms'],
            completion_to_receipt_ms=result['completion_to_receipt_ms'],
            actor_ms=comp['actor_ms'],value_selection_ms=comp['value_selection_ms'])
        q['complete_chain_ms']=q['wall_executor_service_ms']+result['actual_roundtrip_ms']
        self.jobs.append(dict(origin_tick=origin,worker_started_s=result['worker_started_s']-self.wall_started,
            worker_completed_s=result['ready_s'],parent_received_s=result['received_s'],
            worker_started_abs_s=result['worker_started_s'],worker_completed_abs_s=result['worker_completed_s'],
            parent_received_abs_s=self.wall_started+result['received_s'],
            roundtrip_ms=result['actual_roundtrip_ms'],compute_ms=result['compute_ms'],**comp,discarded_after_episode=wait))
        if not wait:self.pending=result
    def decide(self,obs):
        began=time.perf_counter()
        # Receive at the event time, allowing work that finishes between servo
        # boundaries to enter this cycle. Reserve 15 ms for the unchanged
        # executor; this is a scheduling allocation, never a claimed hard bound.
        cutoff=self.wall_started+(self.tick+1)*self.cfg['dt']-self.cfg['sub_dt']-.015
        wait=min(.065,max(0.,cutoff-time.perf_counter())) if self.planner.inflight is not None else 0.
        self.receive_event(timeout=wait)
        self.receive_ms=1000*(time.perf_counter()-began)
        self.skip_cycle=self.wall_lateness_ms+self.receive_ms>=self.cfg['dt']*1000
        control,timing=super().decide(obs)
        timing['actual_dispatch_abs_s']=time.perf_counter()
        timing['actual_dispatch_s']=timing['actual_dispatch_abs_s']-self.wall_started
        return control,timing

def episode(case,method,folder):
    setup();cfg=read('configs/stage4b.json');env=EventWallEnv(cfg,method)
    obs,_=env.reset(options={'case_seed':case['seed']});initial=obs.copy();env.wall_started=time.perf_counter();wall_epoch=time.time()
    try:
        for tick in range(cfg['max_steps']):
            due=env.wall_started+tick*cfg['dt'];remaining=due-time.perf_counter()
            if remaining>0:time.sleep(remaining)
            env.wall_lateness_ms=max(0.,1000*(time.perf_counter()-due))
            _,_,term,trunc,_=env.transition();env.current_records.append(env.last_record)
            if term or trunc:break
        wall=time.perf_counter()-env.wall_started
        if env.planner.inflight is not None:env.receive_event(True)
        row=finish_row(env,case,method,env.current_records,Path(folder),initial,wall)
        row.update(extra_metrics(env.current_records,cfg),profile='actual_wall_clock',mode='continuous_wall_clock_event_receive',
            verification_split=case['verification_split'],policy_updates=0,planner_jobs=len(env.jobs),
            wall_start_monotonic_s=env.wall_started,wall_start_unix_s=wall_epoch,
            skipped_ticks=sum(z['timing']['skipped_tick'] for z in env.current_records))
        for key in ['actor_ms','value_selection_ms','roundtrip_ms','compute_ms']:
            values=[z[key] for z in env.jobs];row['mean_'+key]=float(np.mean(values)) if values else None;row['p95_'+key]=float(np.percentile(values,95)) if values else None
        save(Path(folder)/'rows'/f'{case["id"]}_{method}.json',row)
        save(Path(folder)/'events'/f'{case["id"]}_{method}_jobs.json',env.jobs);return row
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--methods',nargs='+',default=['frozen_sac','plain_sac_matched','intervention_only_sac','frozen_sac_recoursescorer','qcrac_sac'])
    p.add_argument('--smoke',action='store_true');a=p.parse_args();setup()
    cfg=read('configs/stage4b.json');cases=[c for c in cfg['development_cases'] if c.get('layout') in [511,620,810005,810011] and (c['seed']%2)]
    cases += [next(c for c in cfg['development_cases'] if c['category']=='irregular_static')]
    if a.smoke:cases=cases[:1]
    folder=ROOT/('wall_smoke' if a.smoke else 'wall');folder.mkdir(parents=True,exist_ok=True)
    for sub in ['rows','events','traces']:(folder/sub).mkdir(exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from src.stage4a_verification.common import resource_snapshot
    save(folder/'resources_before.json',resource_snapshot());rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(episode,c,m,str(folder)) for c in cases for m in a.methods if not (folder/'rows'/f'{c["id"]}_{m}.json').exists()]
        for f in as_completed(futures):rows.append(f.result());print(json.dumps(rows[-1]),flush=True)
    rows=[read(p) for p in (folder/'rows').glob('*.json')];csv_write(folder/'summary.csv',rows)
    save(folder/'completed.json',dict(episodes=len(rows),mode='actual_wall_clock'))
    save(folder/'resources_after.json',resource_snapshot())
if __name__=='__main__':main()
