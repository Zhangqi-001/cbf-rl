"""Independent nominal and candidate channels for the finite-contract executor.

The dynamics, finite verifier and scoring rule are inherited. Candidate work
never blocks the nominal worker in split modes; both channels carry only
lawful observations and the already committed two-input prefix.
"""
import copy
import multiprocessing as mp
import pickle
from time import perf_counter,sleep
from types import SimpleNamespace

import numpy as np

from .async_contract import ContractWallEnv,graph_hash
from .contract_recourse import ContractRecourseEnv
from .plan_retention import FinitePlan
from .common import setup,load_base
from src.stage4b.planner import DirectPlanner
from src.stage3e.execution import prediction,propagated


def worker(connection,cfg,kind):
    setup(kind!='candidate')
    import sys
    sys.modules.setdefault('pyarrow',None)
    from .scenes import install
    from .exact_cache import install as install_cache
    from tools.contract_runtime import install_task_score_guard
    from .joint_recourse import checked_options
    from .reserve_guard import prepare
    install();install_cache();install_task_score_guard()
    warm_started=perf_counter()
    if kind!='candidate':
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.1)
        base=load_base('cuda')
        for _ in range(3):base.predict(np.zeros(72,np.float32),deterministic=True)
        torch.cuda.synchronize()
        callback=lambda p,_:base.predict(np.asarray(p['observation'],np.float32),deterministic=True)[0]
        device=torch.cuda.get_device_name()
    else:
        callback=lambda *_:None;device='cpu'
    planner=DirectPlanner(cfg,SimpleNamespace(learning_variant='frozen_sac'),callback)
    connection.send(dict(ready=True,device=device,kind=kind,load_and_warm_ms=1000*(perf_counter()-warm_started)))
    nominal_pause_done=search_pause_done=False
    try:
        while True:
            p=connection.recv()
            if p is None:break
            if 'reset_seed' in p:
                began=perf_counter();planner.reset(p['reset_seed'])
                nominal_pause_done=search_pause_done=False
                candidate_safety=copy.deepcopy(planner.env.safety,{
                    id(planner.env.map):planner.env.map,id(planner.env.navigator):planner.env.navigator,
                    id(planner.env.graph):planner.env.graph})
                connection.send(dict(reset=True,graph_sha256=graph_hash(planner.env.graph),reset_ms=1000*(perf_counter()-began)))
                continue
            began=perf_counter();pause=0.
            if kind!='candidate' and cfg.get('nominal_pause_s',0)>0 and not nominal_pause_done and p['tick']>=10:
                pause=cfg['nominal_pause_s'];sleep(pause);nominal_pause_done=True
            if kind!='candidate':
                result=planner.solve(p)
                nominal_done=perf_counter()
            else:
                planner.context(p);result={};nominal_done=began
            need=kind in ['candidate','bundled']
            options=[];search_started=perf_counter();search_pause=0.
            if need:
                if cfg.get('candidate_pause_s',0)>0 and not search_pause_done and p['tick']>=30:
                    search_pause=cfg['candidate_pause_s'];sleep(search_pause);search_pause_done=True
                belief=propagated(planner.env.belief,p['tick']+1)
                anchor=prediction(p['state'],np.asarray(p['prefix'])[:1],cfg)[-1]
                prepare(candidate_safety,anchor,belief)
                view=SimpleNamespace(ego=anchor,current=np.asarray(p['prefix'])[1],scheduled=None,
                    tick=p['tick']+1,belief=belief,safety=candidate_safety,cfg=cfg,
                    map=planner.env.map,navigator=planner.env.navigator,parameters=cfg['contract_parameters'])
                options=checked_options(view)
            done=perf_counter()
            result.update(kind=kind,observation_tick=p['tick'],apply_tick=p['apply_tick'],
                worker_started_s=began,worker_completed_s=done,nominal_completed_s=nominal_done,
                nominal_compute_ms=1000*(nominal_done-began),
                search_ms=1000*(done-search_started) if need else 0.,
                candidate_plans=[o[1] for o in options],candidate_anchor_tick=p['tick']+1,
                candidate_anchor_state=prediction(p['state'],np.asarray(p['prefix'])[:1],cfg)[-1],
                candidate_committed_input=np.asarray(p['prefix'])[1].copy(),
                stress_pause_s=pause,candidate_pause_s=search_pause,
                total_worker_ms=1000*(done-began),compute_ms=result.get('compute_ms',0.))
            connection.send_bytes(pickle.dumps(result,protocol=5))
    finally:
        planner.close();connection.close()


class Channel:
    def __init__(self,cfg,owner,kind):
        self.owner=owner;self.kind=kind;context=mp.get_context('spawn')
        self.connection,child=context.Pipe()
        self.process=context.Process(target=worker,args=(child,cfg,kind))
        self.process.start();child.close()
        assert self.connection.poll(60),'Planner startup timeout'
        self.ready=self.connection.recv();assert self.ready['ready']
        self.inflight=None

    def reset(self,seed):
        assert self.inflight is None
        self.connection.send(dict(reset_seed=int(seed)))
        assert self.connection.poll(60),'Planner reset timeout'
        self.reset_receipt=self.connection.recv();assert self.reset_receipt['reset']
        assert self.reset_receipt['graph_sha256']==graph_hash(self.owner.graph)

    def submit(self,packet,wall_start):
        assert self.inflight is None
        began=perf_counter();self.connection.send(packet)
        self.inflight=dict(origin_tick=packet['tick'],send_s=began-wall_start)
        return 1000*(perf_counter()-began)

    def receive(self,wall_start,timeout=0.):
        if self.inflight is None or not self.connection.poll(timeout):return None
        began=perf_counter();result=pickle.loads(self.connection.recv_bytes());done=perf_counter()
        result.update(received_s=done-wall_start,ready_s=result['worker_completed_s']-wall_start,
            actual_receive_ms=1000*(done-began),send_s=self.inflight['send_s'])
        result['roundtrip_ms']=1000*(done-wall_start-self.inflight['send_s'])
        self.inflight=None;return result

    def close(self):
        if self.process.is_alive():
            try:self.connection.send(None)
            except (BrokenPipeError,EOFError,OSError):pass
            self.process.join(15)
            if self.process.is_alive():self.process.terminate();self.process.join(5)
        self.connection.close()


class ProtocolPlanner:
    def __init__(self,cfg,owner,mode):
        self.owner,self.mode=owner,mode
        self.nominal=Channel(cfg,owner,'bundled' if mode=='bundled_all' else 'nominal')
        self.candidate=Channel(cfg,owner,'candidate') if mode.startswith('split_') else None
        self.ready=self.nominal.ready
        self.request=self.last_result=None;self.external_ms=0.
        self.search_submissions=[]

    @property
    def inflight(self):return self.nominal.inflight

    def reset(self,seed):
        self.nominal.reset(seed)
        if self.candidate:self.candidate.reset(seed)
        self.reset_receipt=self.nominal.reset_receipt
        self.candidate_reset_receipt=self.candidate.reset_receipt if self.candidate else None
        self.last_result=None;self.search_submissions=[]

    def submit(self,packet,wall_start):
        began=perf_counter();self.nominal.submit(packet,wall_start)
        if self.candidate and self.candidate.inflight is None:
            reason='every_available_request' if self.mode=='split_all' else self.owner.search_demand()
            if reason:
                self.candidate.submit(packet,wall_start)
                self.search_submissions.append(dict(origin_tick=packet['tick'],reason=reason,
                    sent_s=self.candidate.inflight['send_s']))
                if self.owner.entry_wait_tick is not None:self.owner.entry_requested_tick=packet['tick']
        return 1000*(perf_counter()-began)

    def close(self):
        try:self.nominal.close()
        finally:
            if self.candidate:self.candidate.close()


class SplitContractEnv(ContractWallEnv):
    def __init__(self,cfg,mode,parameters,entry_parameters):
        self.parameters,self.entry_parameters=parameters,entry_parameters
        self.choice_method='static_uniform';self.protocol_mode=mode;self.offload=mode!='local_search'
        ContractRecourseEnv.__init__(self,cfg,'frozen_sac',lambda *_:None,script={'ticks':[]})
        self.planner.close();self.planner=ProtocolPlanner(cfg,self,mode)
        self.wall_started=None;self.wall_lateness_ms=self.receive_ms=self.last_submit_ms=0.
        self.skip_cycle=False;self.current_records,self.jobs,self.search_jobs=[],[],[]
        self.search_plans=[];self.search_source=None
        self.entry_wait_tick=self.entry_requested_tick=None

    def reset(self,**kwargs):
        self.entry_wait_tick=self.entry_requested_tick=None
        result=super().reset(**kwargs)
        assert self.protocol_mode==self.planner.mode,'Protocol must not use inherited safety mode'
        return result

    def search_demand(self):
        if self.entry_wait_tick is not None:
            if self.entry_requested_tick is None:return 'entry_trigger_waiting'
            if self.search_source is None or self.search_source<self.entry_requested_tick:
                return 'entry_trigger_retry'
        if self.handoff_enabled:
            due=max(self.handoff_min_until,self.handoff_last_search+self.parameters['moving_prefix_ticks'])
            if self.tick+1>=due and (self.search_source is None or self.search_source<due-1):
                return 'one_boundary_before_handoff'
        return None

    def set_handoff(self,plan,mode):
        if plan.tick!=self.tick:
            original_tick,original_end=plan.tick,plan.end_tick
            check,path,inputs=plan.verify(self.safety,self.ego,self.current,self.belief)
            assert check['valid'],'Only a current, fully rechecked remainder may be adopted'
            # Adapt the original same-boundary entry interface by slicing the
            # checked absolute remainder. This never adds intervals or extends
            # its expiry, and integration starts at the actual current state.
            plan=FinitePlan(self.tick,path.copy(),inputs.copy(),plan.source,plan.first,plan.suffix)
            assert plan.end_tick==original_end
            self.adopted_remainders.append(dict(original_tick=original_tick,adopted_tick=self.tick,
                original_end_tick=original_end,adopted_end_tick=plan.end_tick,
                dropped_intervals=self.tick-original_tick,check=check))
        return super().set_handoff(plan,mode)

    def enter(self,selected,timing,executor_ok):
        if self.protocol_mode!='split_demand' or self.handoff_enabled:
            return super().enter(selected,timing,executor_ok)
        h=self.parameters['moving_prefix_ticks']
        rest=self.entry_rest_ticks+1 if self.ego[3]<self.entry_parameters['near_rest_mps'] and self.entry_moved else 0
        trigger=self.entry_detection_pending or (self.belief.detected_ever and not self.entry_detection_seen) or rest>=h
        due=self.tick-self.entry_last_search>=h and self.tick>=self.entry_cooldown_until
        if trigger and due and executor_ok:
            if self.entry_wait_tick is None:self.entry_wait_tick=self.tick;self.entry_requested_tick=None
            ready=(self.entry_requested_tick is not None and self.search_source is not None
                and self.search_source>=self.entry_requested_tick)
            if not ready:
                # Continue the original legal dispatch while a candidate batch
                # is outstanding. Update all original trigger bookkeeping, but
                # do not commit an artificial original maneuver before options
                # for this entry request have even arrived.
                super().enter(selected,timing,False)
                self.entry_detail.update(candidate_batch_deferred=True,physical_executor_ok=True,
                    deferred_from_tick=self.entry_wait_tick)
                return
        super().enter(selected,timing,executor_ok)
        if self.entry_detail.get('searched'):
            self.entry_detail['candidate_batch_deferred']=False
            self.entry_wait_tick=self.entry_requested_tick=None

    def _record_message(self,result,channel,wait):
        j=dict(kind=result['kind'],origin_tick=result['observation_tick'],apply_tick=result['apply_tick'],
            worker_started_s=result['worker_started_s']-self.wall_started,
            worker_completed_s=result['ready_s'],parent_received_s=result['received_s'],
            nominal_completed_s=result['nominal_completed_s']-self.wall_started,
            nominal_compute_ms=result['nominal_compute_ms'],compute_ms=result['compute_ms'],
            total_worker_ms=result['total_worker_ms'],roundtrip_ms=result['roundtrip_ms'],
            search_ms=result['search_ms'],stress_pause_s=result['stress_pause_s'],
            candidate_pause_s=result['candidate_pause_s'],candidate_anchor_tick=result['candidate_anchor_tick'],
            candidate_anchor_state=result['candidate_anchor_state'].tolist(),
            candidate_committed_input=result['candidate_committed_input'].tolist(),
            candidates=len(result['candidate_plans']),discarded_after_episode=wait)
        if channel=='nominal':
            self.jobs.append(j);self.planner.last_result=result
            if not wait:self.pending=result
        else:self.search_jobs.append(j)
        if not wait and result['kind'] in ['bundled','candidate']:
            self.search_plans=result['candidate_plans'];self.search_source=result['observation_tick']

    def receive_event(self,wait=False,timeout=0.):
        planner=self.planner
        if planner.candidate:
            result=planner.candidate.receive(self.wall_started)
            if result is not None:self._record_message(result,'candidate',wait)
        result=planner.nominal.receive(self.wall_started,60 if wait else min(timeout,self.cfg['protocol_receive_wait_s']))
        if result is not None:self._record_message(result,'nominal',wait)
        if planner.candidate:
            result=planner.candidate.receive(self.wall_started,60 if wait else 0.)
            if result is not None:self._record_message(result,'candidate',wait)
        if wait:
            assert planner.nominal.inflight is None
            assert planner.candidate is None or planner.candidate.inflight is None

    def decide(self,obs):
        self.adopted_remainders=[]
        u,timing=super().decide(obs)
        timing.update(protocol_mode=self.protocol_mode,nominal_candidate_channels_independent=self.planner.candidate is not None,
            candidate_source_tick=self.search_source,entry_wait_tick=self.entry_wait_tick,
            adopted_absolute_remainders=self.adopted_remainders)
        return u,timing
