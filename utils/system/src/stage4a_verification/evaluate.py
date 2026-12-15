"""Common empirical service clocks and separate real asynchronous CPU episodes."""
import json
import os
import pickle
from pathlib import Path
from time import perf_counter,sleep
import numpy as np
from src.stage4a.env import LearningEnv
from src.stage4a.planner import Planner
from src.stage4a.evaluate import finish_row
from src.stage3e.env import ExecutionEnv
from src.stage3e.execution import prediction
from src.stage2.safety import SCALE
from .controlled_clock import ControlledExecution
from .common import ROOT,CONFIG,read,sha,checkpoint,resource_snapshot


class ControlledEnv(LearningEnv,ControlledExecution):
    def __init__(self,cfg,method,script,policy):
        self.delay_script=script;self.clock=None
        super().__init__(cfg,method,training=False,policy=policy)

    def decide(self,obs):
        measured_observe=self.observe_ms
        self.clock=self.delay_script['ticks'][self.tick]
        self.observe_ms=self.clock['observation_ms']
        try:
            u,timing=super().decide(obs)
        finally:self.observe_ms=measured_observe
        timing.update(mode='common_empirical_delay',delay_profile=self.delay_script['profile'],delay_tick=self.tick,
            external_executor_ms=self.clock['executor_ms'],external_planner_ms=self.clock['planner_ms'],
            measured_observation_ms=measured_observe,source_delay_tick=self.clock['source_tick'],
            cyclic_extension=self.clock['extended'])
        if timing['planner_launched']:
            timing['proposal_request']=self.planner.last_result['request'].tolist()
            timing['proposal_nominal']=self.planner.last_result['nominal'].tolist()
        return u,timing


class AsyncPlanner(Planner):
    def __init__(self,cfg,policy):
        super().__init__(cfg,policy);self.inflight=None;self.last_result=None

    def submit(self,packet,wall_start):
        assert self.inflight is None
        sent=perf_counter();self.connection.send(packet)
        elapsed=1000*(perf_counter()-sent)
        self.inflight=dict(origin_tick=packet['tick'],send_s=sent-wall_start,submit_ms=elapsed)
        return elapsed

    def receive(self,wall_start,wait=False):
        if self.inflight is None or not self.connection.poll(120 if wait else 0):return None
        began=perf_counter();result=pickle.loads(self.connection.recv_bytes());received=perf_counter()-wall_start
        result['ready_s']=received
        result['actual_receive_ms']=1000*(perf_counter()-began)
        result['actual_roundtrip_ms']=1000*(received-self.inflight['send_s'])
        result['actual_submit_ms']=self.inflight['submit_ms']
        result['roundtrip_ms']=result['actual_roundtrip_ms']
        result['ipc_and_scheduling_ms']=max(0.,result['actual_roundtrip_ms']-result['compute_ms'])
        self.inflight=None;self.last_result=result
        return result


class WallEnv(LearningEnv):
    """Original executor, real nonblocking planner and committed-input handling."""
    def __init__(self,cfg,method,policy):
        super().__init__(cfg,method,training=False,policy=policy)
        self.planner=AsyncPlanner(cfg,policy)
        self.wall_started=None;self.wall_lateness_ms=0.;self.receive_ms=0.
        self.skip_cycle=False;self.last_submit_ms=0.

    def _application_metadata(self,apply_input=False):
        scheduled=self.scheduled
        if scheduled is not None:
            diff=self.ego-scheduled['predicted_state'];diff[2]=(diff[2]+np.pi)%(2*np.pi)-np.pi
            if abs(diff).max()<=self.cfg['stage3e_state_tolerance']:
                self.current_meta=scheduled.get('meta')
                if apply_input:
                    self.current=scheduled['control'].copy();self.current_observation_tick=scheduled['observation_tick']
        self.last_applied_meta=self.current_meta

    def decide(self,obs):
        started=perf_counter();self._application_metadata(apply_input=self.skip_cycle)
        c=self.cfg;now=self.tick*c['dt'];deadline=now+c['dt']
        measured_observe=self.observe_ms
        if self.skip_cycle:
            self.scheduled=dict(control=self.current.copy(),predicted_state=prediction(self.ego,[self.current],c)[-1],
                apply_tick=self.tick+1,observation_tick=self.current_observation_tick,scope='wall_skipped_cycle_hold',meta=self.current_meta)
            timing=dict(planner_launched=False,planner_accepted=False,stale_rejected=False,feedback_takeover=False,
                switch_failure=False,executor_deadline_miss=True,continuation_scope='wall_skipped_cycle_hold',
                applied_source=(self.last_applied_meta or {}).get('source','initial_hold'),recovery_result=None,recovery_probe_ms=0.,
                feedback_compute_ms=0.,planner_roundtrip_ms=0.,planner_compute_ms=0.,ipc_ms=0.,application_state_error=0.,
                selected_finite=False,selected_immediate=False,selected_margins={'static':-100.,'full':-100.,'immediate':-100.})
            self.last_status=dict(backup_used=True,backup_failure=True)
            u=self.current.copy();self.last_submit_ms=0.
        else:
            pending=self.pending;planner=self.planner;old_nominal=self.nominal.copy();old_intent=self.safety.last_intent.copy()
            # Include actual scheduling lateness in the original physical deadline.
            # advance() observes after the preceding physical boundary. Its
            # work is already included in lateness; adding it again would
            # charge observation twice against this cycle's deadline.
            self.observe_ms=self.wall_lateness_ms+self.receive_ms
            self.planner=None
            try:u,timing=ExecutionEnv.decide(self,obs)
            finally:self.planner=planner;self.observe_ms=measured_observe
            if timing['planner_accepted'] and pending is not None:
                meta=dict(origin_tick=pending['observation_tick'],nominal=pending['nominal'].tolist(),
                    request=pending['request'].tolist(),recovery=pending.get('recovery'),source='planner')
            elif timing['feedback_takeover']:meta=dict(origin_tick=self.tick,source='feedback',recovery=None)
            else:meta=self.current_meta
            self.scheduled['meta']=meta
            timing.update(applied_source=(self.last_applied_meta or {}).get('source','initial_hold'),
                          recovery_probe_ms=0.,recovery_result=None)
            self.last_submit_ms=0.
            elapsed_s=perf_counter()-self.wall_started
            if planner.inflight is None and self.pending is None and elapsed_s<=deadline-c['sub_dt']:
                packet=dict(tick=self.tick,apply_tick=self.tick+2,state=self.ego.copy(),
                    prefix=np.array([self.current,self.scheduled['control']]),observation=obs.copy(),
                    active=self.belief.active.copy(),detected_ever=bool(self.belief.detected_ever))
                self.last_submit_ms=planner.submit(packet,self.wall_started)
                timing.update(planner_launched=True,planner_observation_s=now,planner_start_s=elapsed_s,
                    planner_application_s=(self.tick+2)*c['dt'])
            if perf_counter()-self.wall_started>deadline-c['sub_dt']:
                # A late calculation cannot replace the already committed plant input.
                self.scheduled.update(control=self.current.copy(),scope='wall_dispatch_deadline_miss_uncertified',
                    observation_tick=self.current_observation_tick,meta=self.current_meta)
                timing.update(planner_accepted=False,feedback_takeover=False,executor_deadline_miss=True,
                    continuation_scope='wall_dispatch_deadline_miss_uncertified',selected_finite=False,selected_immediate=False)
                self.nominal=old_nominal;self.safety.last_intent=old_intent
                self.safety.previous_intervention=float(np.linalg.norm((self.current-self.nominal)/SCALE))
                self.last_status=dict(backup_used=True,backup_failure=True)
        service_ms=measured_observe+self.receive_ms+1000*(perf_counter()-started)
        timing.update(mode='continuous_wall_clock',wall_executor_service_ms=service_ms,executor_ms=service_ms,
            complete_chain_ms=service_ms,wall_full_chain_ms=service_ms,start_lateness_ms=self.wall_lateness_ms,
            measured_observation_ms=measured_observe,submit_ms=self.last_submit_ms,receive_ms=self.receive_ms,
            skipped_tick=self.skip_cycle,observation_age_at_application_ms=1000*(now-self.current_observation_tick*c['dt']))
        self.last_timing=timing
        return u,timing

    def advance(self,control):
        # Computation never advances or freezes the target clock selectively.
        # Missed cycles keep the committed input and are integrated in order.
        remaining=self.wall_started+(self.tick+1)*self.cfg['dt']-perf_counter()
        if remaining>0:sleep(remaining)
        return super().advance(control)


def extra_metrics(records,cfg):
    inputs=np.array([z['physical_input'] for z in records])
    delta=np.linalg.norm(np.diff(np.vstack([np.zeros(2),inputs]),axis=0)/SCALE,axis=1)
    moving=np.array([max(z['state'][3],z['state_after'][3])>=.1 for z in records])
    distance=sum(np.linalg.norm(np.array(z['state_after'])[:2]-np.array(z['state'])[:2]) for z in records)
    applied=[z['applied_meta'] for z in records]
    return dict(travelled_m=float(distance),moving_steps=int(moving.sum()),moving_time_s=float(moving.sum()*cfg['dt']),
        moving_tv=float(delta[moving].sum()),idle_tv=float(delta[~moving].sum()),
        tv_per_m=float(delta.sum()/distance) if distance>1e-10 else None,
        moving_tv_per_s=float(delta[moving].sum()/(moving.sum()*cfg['dt'])) if moving.any() else None,
        no_backup_before_detection=sum(z['timing']['continuation_scope']=='best_effort_no_valid_backup' and not z['detected_ever'] for z in records),
        no_backup_after_detection=sum(z['timing']['continuation_scope']=='best_effort_no_valid_backup' and z['detected_ever'] for z in records),
        first_rest_s=next((z['t'] for z in records if z['state_after'][3]<.1 and z['t']>1.),None),
        actual_applied_policy_commands=len({z.get('origin_tick') for z in applied if z.get('source')=='planner'}))


def controlled_episode(case,method,profile,output,intervention=None):
    cfg=read('configs/stage4a.json');script_path=ROOT/'latency_scripts'/profile/f'{case["id"]}.json'
    script=read(script_path);env=ControlledEnv(cfg,method,script,checkpoint(cfg,method))
    obs,_=env.reset(options={'case_seed':case['seed']});initial=obs.copy();records=[];started=perf_counter()
    try:
        for tick in range(cfg['max_steps']):
            env.planner.request=(np.asarray(intervention['request'],float) if intervention and
                intervention['start_tick']<=tick<intervention['end_tick'] else None)
            _,_,terminated,truncated,_=env.transition()
            records.append(env.last_record)
            if terminated or truncated:break
        row=finish_row(env,case,method,records,Path(output),initial,perf_counter()-started)
        row.update(extra_metrics(records,cfg),profile=profile,mode='common_empirical_delay',verification_split=case['verification_split'],
            latency_script=str(script_path),latency_script_sha256=sha(script_path),policy_updates=0,
            cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)
        if intervention:row['diagnostic_intervention']=intervention
        return row
    finally:env.close()


def wall_episode(case,method,output):
    cfg=read('configs/stage4a.json');env=WallEnv(cfg,method,checkpoint(cfg,method));jobs=[];records=[]
    obs,_=env.reset(options={'case_seed':case['seed']});initial=obs.copy();before=resource_snapshot()
    env.wall_started=perf_counter()
    def receive(wait=False):
        result=env.planner.receive(env.wall_started,wait)
        if result is None:return 0.
        origin=result['observation_tick'];timing=records[origin]['timing']
        probe=result.get('recovery')
        timing.update(planner_roundtrip_ms=result['actual_roundtrip_ms'],planner_compute_ms=result['compute_ms'],
            policy_ms=result['policy_ms'],recovery_probe_ms=(probe or {}).get('compute_ms',0.),recovery_result=probe,
            ipc_ms=result['ipc_and_scheduling_ms'],proposal_request=result['request'].tolist(),proposal_nominal=result['nominal'].tolist(),
            planner_end_s=result['ready_s'],actual_receive_ms=result['actual_receive_ms'],
            planner_safety_other_ms=max(0.,result['compute_ms']-result['policy_ms']-(probe or {}).get('compute_ms',0.)))
        timing['wall_full_chain_ms']=timing['wall_executor_service_ms']+result['actual_roundtrip_ms']
        timing['complete_chain_ms']=timing['wall_full_chain_ms']
        jobs.append(dict(origin_tick=origin,arrival_s=result['ready_s'],roundtrip_ms=result['actual_roundtrip_ms'],
            compute_ms=result['compute_ms'],policy_ms=result['policy_ms'],discarded_after_episode=wait))
        if not wait:env.pending=result
        return result['actual_receive_ms']
    try:
        for tick in range(cfg['max_steps']):
            due=env.wall_started+tick*cfg['dt'];remaining=due-perf_counter()
            if remaining>0:sleep(remaining)
            env.wall_lateness_ms=max(0.,1000*(perf_counter()-due))
            env.receive_ms=receive()
            env.skip_cycle=env.wall_lateness_ms+env.receive_ms>=cfg['dt']*1000
            _,_,terminated,truncated,_=env.transition()
            records.append(env.last_record)
            if terminated or truncated:break
        wall=perf_counter()-env.wall_started
        if env.planner.inflight is not None:
            assert env.planner.connection.poll(120),'Outstanding own planner did not return'
            receive(True)
        row=finish_row(env,case,method,records,Path(output),initial,wall)
        row.update(extra_metrics(records,cfg),profile='actual_wall_clock',mode='continuous_wall_clock',
            verification_split=case['verification_split'],policy_updates=0,
            cpu_affinity=sorted(os.sched_getaffinity(0)),resource_before=before,resource_after=resource_snapshot(),
            skipped_ticks=sum(z['timing']['skipped_tick'] for z in records),planner_jobs=len(jobs))
        (Path(output)/'events'/f'{case["id"]}_{method}_jobs.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
        return row
    finally:env.close()
