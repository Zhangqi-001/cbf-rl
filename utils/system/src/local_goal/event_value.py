"""Legal contract-event features and a matched offline queue model.

The offline clock is a label-generation model, not an actual-clock result.
Runtime safety still uses the unchanged finite verifier and Stage3E hooks.
"""
import copy
from contextlib import contextmanager
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import joint_recourse as joint
from .contract_recourse import ContractRecourseEnv
from .decision_consequence import features,LawfulDecisionView,specification,STATE_DIM
from .split_contract import SplitContractEnv
from .plan_retention import FinitePlan
from .reserve_guard import prepare
from src.stage3e.execution import prediction,propagated
from src.stage2.safety import SCALE


GENERATE=joint.checked_options
FORECAST=(0,10,20,30,46)
QUEUE_DIM=32
BELIEF_DIM=len(FORECAST)*12*3
EVENT_STATE_DIM=STATE_DIM+2*QUEUE_DIM+BELIEF_DIM+3


def request_record(packet,now,cfg,source,age_s=None):
    if packet is None:return dict(source=source,outstanding=False),np.zeros(QUEUE_DIM,np.float32)
    prefix=np.asarray(packet['prefix']);state=np.asarray(packet['state']);lead=prediction(state,prefix,cfg)[-1]
    angle=lead[2]-state[2];delta=lead[:2]-state[:2];theta=state[2]
    q=np.r_[1.,(now-packet['tick'])/10,(packet['apply_tick']-now)/10,
        prefix.ravel()/np.tile(SCALE,2),state[3]/cfg['vmax'],
        [np.cos(theta)*delta[0]+np.sin(theta)*delta[1],-np.sin(theta)*delta[0]+np.cos(theta)*delta[1]],
        np.sin(angle),np.cos(angle),lead[3]/cfg['vmax'],
        len(packet['active'])/500,float(packet['detected_ever']),
        np.asarray(packet['observation'])[:12],np.zeros(5)]
    assert len(q)==QUEUE_DIM
    return dict(source=source,outstanding=True,packet=packet,elapsed_s=age_s),np.clip(q,-1,1).astype(np.float32)


def event_features(env,options):
    x,d=features(LawfulDecisionView(env),options)
    packets=env.known_request_packets()
    raw=[];queues=[]
    for name in ['nominal','candidate']:
        record,q=request_record(packets[name],env.tick,env.cfg,name)
        raw.append(record);queues.append(q)
    occupancy=[];theta=env.ego[2]
    for t in FORECAST:
        points=env.belief.future(t*env.cfg['dt']);bins=np.zeros((12,3))
        if len(points):
            delta=points-env.ego[:2];distance=np.linalg.norm(delta,axis=1)
            bearing=(np.arctan2(delta[:,1],delta[:,0])-theta+np.pi)%(2*np.pi)
            sector=np.minimum(11,(bearing/(2*np.pi)*12).astype(int))
            radial=np.digitize(distance,[3.,7.])
            np.add.at(bins,(sector,radial),1)
        occupancy.extend(np.log1p(bins).ravel()/6.)
    raw_belief=dict(tick=env.belief.tick,active=env.belief.active.copy(),memory=env.belief.memory.copy(),
        expiry=env.belief.expiry.copy(),detected_ever=bool(env.belief.detected_ever))
    state=np.r_[x,*queues,occupancy,float(env.entry_wait_tick is not None),
        0 if env.entry_wait_tick is None else (env.tick-env.entry_wait_tick)/10,
        0 if env.search_source is None else (env.tick-env.search_source)/10].astype(np.float32)
    assert state.shape==(EVENT_STATE_DIM,) and np.isfinite(state).all()
    lawful=dict(ego=env.ego.copy(),current=env.current.copy(),scheduled=copy.deepcopy(env.scheduled),
        nominal=env.nominal.copy(),current_observation_tick=env.current_observation_tick,
        belief=raw_belief,requests=raw,pending_received=copy.deepcopy(env.pending),
        search_source=env.search_source,entry_wait_tick=env.entry_wait_tick,
        entry_requested_tick=env.entry_requested_tick,handoff_min_until=env.handoff_min_until,
        handoff_last_search=env.handoff_last_search,
        handoff=None if not env.handoff_enabled else dict(tick=env.handoff_plan.tick,
            end_tick=env.handoff_plan.end_tick,controls=env.handoff_plan.controls.copy(),
            path=env.handoff_plan.path.copy(),kind=env.maneuver_kind),
        history=[(t,v.copy()) for t,v in env.lawful_history])
    return state,d,lawful


class EventCaptureMixin:
    """All labels are produced later; this hook only sees legal controller data."""
    event_selector=None

    @contextmanager
    def decision_hook(self):
        previous=joint.choose
        def choose(env,options):
            default,details=previous(env,options);began=perf_counter()
            x,d,lawful=event_features(self,options)
            phase='handoff' if self.handoff_enabled else 'entry'
            original=next((i for i,o in enumerate(options) if o[0]=='original'),None)
            static=details['selected_index'];best=static
            forced=self.force_decision is not None and (self.tick,phase)==tuple(self.force_decision[:2])
            if forced:
                assert not self.force_consumed
                best=int(self.force_decision[2]);self.force_consumed=True
            elif self.event_selector is not None and original is not None and len(options)>1:
                best=int(self.event_selector(x,d,original,static))
            assert 0<=best<len(options)
            details.update(selected_index=best,selected_kind=options[best][0],
                selected_first=options[best][1].first,selected_suffix=options[best][1].suffix)
            self.decision_event=dict(tick=self.tick,phase=phase,x=x,descriptors=d,lawful=lawful,
                original_index=original,static_index=static,selected_index=best,
                static_scores=details['candidate_task_scores'],
                options=[specification(o) for o in options],forced_offline_choice=forced,
                feature_and_selection_ms=1000*(perf_counter()-began),
                online_hidden_truth_used=False,future_delay_used=False,persistent_certified=False)
            return options[best],details
        joint.choose=choose
        try:yield
        finally:joint.choose=previous


class VirtualPlanner:
    """A known fixed service model; unavailable results stay out of features."""
    def __init__(self,direct,owner):
        self.direct=direct;self.owner=owner;self.last_result=None;self.external_ms=0.;self.request=None
        self.candidate_task=None;self.candidate_packet=None;self.nominal_packet=None

    def reset(self,seed):
        self.direct.reset(seed);self.last_result=None;self.candidate_task=self.candidate_packet=self.nominal_packet=None
        self.candidate_safety=copy.deepcopy(self.direct.env.safety,{
            id(self.direct.env.map):self.direct.env.map,id(self.direct.env.navigator):self.direct.env.navigator,
            id(self.direct.env.graph):self.direct.env.graph})

    def solve(self,packet):
        self.nominal_packet=copy.deepcopy(packet)
        result=self.direct.solve(packet);self.last_result=result
        if self.candidate_task is None and self.owner.search_demand():
            self.candidate_packet=copy.deepcopy(packet)
            self.candidate_task=dict(packet=copy.deepcopy(packet),ready_tick=packet['tick']+1,plans=None)
            if self.owner.entry_wait_tick is not None:self.owner.entry_requested_tick=packet['tick']
        return result

    def finish_work(self):
        task=self.candidate_task
        if task is None or task['plans'] is not None:return
        p=task['packet'];e=self.direct.env;b=propagated(e.belief,p['tick']+1)
        anchor=prediction(p['state'],np.asarray(p['prefix'])[:1],self.owner.cfg)[-1]
        prepare(self.candidate_safety,anchor,b)
        view=SimpleNamespace(ego=anchor,current=np.asarray(p['prefix'])[1],scheduled=None,tick=p['tick']+1,
            belief=b,safety=self.candidate_safety,cfg=self.owner.cfg,map=e.map,navigator=e.navigator,
            parameters=self.owner.parameters)
        task['plans']=[o[1] for o in GENERATE(view)]

    def deliver(self):
        task=self.candidate_task
        if task is not None and task['ready_tick']<=self.owner.tick:
            assert task['plans'] is not None
            self.owner.search_plans=task['plans'];self.owner.search_source=task['packet']['tick']
            self.candidate_task=self.candidate_packet=None

    def close(self):self.direct.close()


class EventModelEnv(EventCaptureMixin,SplitContractEnv):
    """Offline plant and exact safety checks, with declared common service times."""
    def __init__(self,cfg,controller,parameters,entry_parameters):
        self.parameters=parameters;self.entry_parameters=entry_parameters
        self.protocol_mode='split_demand';self.choice_method='static_uniform';self.offload=True
        ContractRecourseEnv.__init__(self,cfg,'frozen_sac',controller,script={'ticks':[]})
        self.planner=VirtualPlanner(self.planner,self)
        self.entry_wait_tick=self.entry_requested_tick=None
        self.search_plans=[];self.search_source=None;self.adopted_remainders=[]
        self.current_records=[]

    def reset(self,**kwargs):
        self.entry_wait_tick=self.entry_requested_tick=None;self.search_plans=[];self.search_source=None
        # SplitContractEnv.reset requires a real protocol planner; use the
        # original plant/controller reset and keep the virtual protocol explicit.
        return ContractRecourseEnv.reset(self,**kwargs)

    def known_request_packets(self):
        # The nominal result is available by the next boundary in this model.
        # A future result is never encoded merely because it was computed offline.
        nominal=None
        if self.pending is not None and self.pending['ready_s']>self.tick*self.cfg['dt']:
            nominal=self.planner.nominal_packet
        return dict(nominal=nominal,candidate=self.planner.candidate_packet)

    def decide(self,observation):
        self.planner.deliver();self.adopted_remainders=[]
        measured=self.observe_ms
        self.clock=dict(observation_ms=0.,executor_ms=20.,recheck_ms=1.,planner_ms=20.,
            planner_compute_ms=19.,ipc_ms=1.,policy_ms=.1)
        # QueueEnv expects a clock script but never passes it to a controller.
        self.delay_script={'ticks':[self.clock]}
        with self.search_hook():u,timing=ContractRecourseEnv.decide(self,observation)
        self.planner.finish_work()
        timing.update(protocol_mode='split_demand_offline_service_model',
            async_candidate_checks=self.search_checks,adopted_absolute_remainders=self.adopted_remainders,
            actual_wall_clock=False,offline_service_model=True)
        self.observe_ms=measured
        return u,timing

    def advance(self,control):
        # Keep the original integration, sensing and evaluator; remove only the
        # real-wall sleep from ContractWallEnv.advance for offline label work.
        from src.stage3e.env import ExecutionEnv
        return ExecutionEnv.advance(self,control)


def clone(env):
    shared=[env.callback.model,env.cfg,env.map,env.graph,env.navigator,env.delay_script,
        env.planner.direct.env.map,env.planner.direct.env.graph,env.planner.direct.env.navigator]
    other=copy.deepcopy(env,{id(x):x for x in shared})
    other.callback.env=other
    assert other.planner.owner is other and other.planner.direct.owner is other
    return other


class KnownChannel:
    def __init__(self,channel):self.channel=channel;self.packet=None
    def __getattr__(self,name):return getattr(self.channel,name)
    def submit(self,packet,wall_start):
        self.packet=copy.deepcopy(packet)
        return self.channel.submit(packet,wall_start)
    def receive(self,*args,**kwargs):
        result=self.channel.receive(*args,**kwargs)
        if result is not None:self.packet=None
        return result
    def reset(self,*args,**kwargs):
        self.packet=None;return self.channel.reset(*args,**kwargs)
    def close(self):self.channel.close()


class EventWallEnv(EventCaptureMixin,SplitContractEnv):
    def __init__(self,cfg,parameters,entry_parameters):
        super().__init__(cfg,'split_demand',parameters,entry_parameters)
        self.planner.nominal=KnownChannel(self.planner.nominal)
        if self.planner.candidate:self.planner.candidate=KnownChannel(self.planner.candidate)
    def known_request_packets(self):
        return dict(nominal=self.planner.nominal.packet,
            candidate=None if self.planner.candidate is None else self.planner.candidate.packet)
