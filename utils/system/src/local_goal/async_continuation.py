"""Lawful background finite continuations with current-queue readmission.

The original candidate channel now also returns complete optional trajectories.
No background scalar is a safety certificate. A currently legal option may be
preferred only after a matching trajectory's absolute remainder passes the
unchanged FinitePlan verifier from the actual state and current belief.
"""
import copy
from contextlib import contextmanager
import multiprocessing as mp
import pickle
from time import perf_counter,sleep
from types import SimpleNamespace

import numpy as np

from . import joint_recourse as joint
from .common import setup
from .async_contract import graph_hash
from .event_value import KnownChannel
from .plan_retention import FinitePlan
from .proposal_refresh import RefreshWallEnv
from .split_contract import Channel,ProtocolPlanner
from .terminal_extension_batch import extension_pack
from .window_chain import NAMES
from src.stage3e.execution import propagated,prediction
from src.stage4b.planner import DirectPlanner


PACKET_KEYS={'tick','apply_tick','state','prefix','observation','active','detected_ever'}
AGE_TICKS=2


def independent_safety(planner,source=None):
    e=planner.env;source=e.safety if source is None else source
    immutable=[e.map,e.navigator,e.graph,e.cfg,e.navigator.graph,e.navigator.node_tree]
    immutable.extend(source.lookout_routes.values())
    return copy.deepcopy(source,{id(v):v for v in immutable})


def build_candidates(planner,safety,packet,cfg):
    assert set(packet)==PACKET_KEYS,('unexpected_online_packet_fields',set(packet)-PACKET_KEYS)
    from .reserve_guard import prepare
    planner.context(packet)
    e=planner.env;belief=propagated(e.belief,packet['tick']+1)
    anchor=prediction(packet['state'],np.asarray(packet['prefix'])[:1],cfg)[-1]
    prepare(safety,anchor,belief)
    # Whitelist only lawful planner inputs. Evaluator target/existence/random
    # fields in the simulation environment are inaccessible to these functions.
    view=SimpleNamespace(ego=anchor,current=np.asarray(packet['prefix'])[1],scheduled=None,
        tick=packet['tick']+1,belief=belief,safety=safety,cfg=cfg,map=e.map,
        navigator=e.navigator,graph=e.graph,parameters=cfg['contract_parameters'])
    began=perf_counter();options=joint.checked_options(view);candidate_ms=1000*(perf_counter()-began)
    extra=perf_counter();hints=[];end=None;option_results=[]
    if options:
        # All worker options use a common absolute end. Two additional hold
        # intervals match the two known queue inputs; an older result is
        # discarded, never re-dated or extended at admission.
        end=max(o[1].end_tick for o in options)+safety.steps+1+AGE_TICKS
        pack=extension_pack(view,options,end,{})
        option_results=pack['results']
        for column,(option,result) in enumerate(zip(options,pack['results'])):
            if not result['valid_extensions']:continue
            family=NAMES.index(result['valid_families'][0]);index=column*len(NAMES)+family
            plan=FinitePlan(view.tick,pack['whole'][:,index].copy(),pack['inputs'][:,index].copy(),
                'async_finite_extension',option[1].first,NAMES[family])
            hints.append(dict(plan=plan,original_tick=option[1].tick,original_end_tick=option[1].end_tick,
                original_first=option[1].first,original_suffix=option[1].suffix,
                original_controls=np.asarray(option[4]).copy(),
                source_active=belief.active.copy(),source_detected_ever=bool(belief.detected_ever),
                source_valid_extensions=result['valid_extensions'],common_end_tick=end))
    return view,options,hints,dict(candidate_ms=candidate_ms,extension_ms=1000*(perf_counter()-extra),
        checked_options=len(options),positive_options=len(hints),common_end_tick=end,
        option_results=option_results,
        max_age_ticks=AGE_TICKS,source_tick=view.tick,source_support_edges=len(belief.active),
        future_observations_assumed=False,online_hidden_truth_used=False,persistent_certified=False)


def worker(connection,cfg):
    setup(False)
    from .scenes import install
    from .exact_cache import install as cache_install
    from tools.contract_runtime import install_task_score_guard
    install();cache_install();install_task_score_guard()
    planner=DirectPlanner(cfg,SimpleNamespace(learning_variant='frozen_sac'),lambda *_:None)
    connection.send(dict(ready=True,device='cpu',kind='candidate',load_and_warm_ms=0.,continuation_enabled=True))
    paused=False
    try:
        while True:
            packet=connection.recv()
            if packet is None:break
            if 'reset_seed' in packet:
                began=perf_counter();planner.reset(packet['reset_seed']);paused=False
                safety=independent_safety(planner)
                connection.send(dict(reset=True,graph_sha256=graph_hash(planner.env.graph),reset_ms=1000*(perf_counter()-began)))
                continue
            began=perf_counter();pause=0.
            if cfg.get('candidate_pause_s',0)>0 and not paused and packet['tick']>=30:
                pause=cfg['candidate_pause_s'];sleep(pause);paused=True
            view,options,hints,detail=build_candidates(planner,safety,packet,cfg)
            done=perf_counter()
            result=dict(kind='candidate',observation_tick=packet['tick'],apply_tick=packet['apply_tick'],
                worker_started_s=began,worker_completed_s=done,nominal_completed_s=began,
                nominal_compute_ms=0.,search_ms=1000*(done-began),candidate_plans=[o[1] for o in options],
                candidate_anchor_tick=view.tick,candidate_anchor_state=view.ego,
                candidate_committed_input=view.current.copy(),stress_pause_s=0.,candidate_pause_s=pause,
                total_worker_ms=1000*(done-began),compute_ms=0.,continuation_hints=hints,continuation=detail)
            connection.send_bytes(pickle.dumps(result,protocol=5))
    finally:planner.close();connection.close()


class ContinuationChannel(Channel):
    def __init__(self,cfg,owner):
        self.owner=owner;self.kind='candidate';context=mp.get_context('spawn')
        self.connection,child=context.Pipe();self.process=context.Process(target=worker,args=(child,cfg))
        self.process.start();child.close()
        assert self.connection.poll(60),'Continuation worker startup timeout'
        self.ready=self.connection.recv();assert self.ready['ready'];self.inflight=None


class ContinuationPlanner(ProtocolPlanner):
    def __init__(self,cfg,owner):
        self.owner=owner;self.mode='split_demand'
        self.nominal=KnownChannel(Channel(cfg,owner,'nominal'))
        self.candidate=KnownChannel(ContinuationChannel(cfg,owner))
        self.ready=self.nominal.ready;self.request=self.last_result=None;self.external_ms=0.
        self.search_submissions=[]


def matching_hint(hint,option,tick):
    plan=hint['plan'];index=int(tick)-plan.tick;inputs=np.asarray(option[4])
    if index<0 or index>AGE_TICKS:return False,'future_or_old_source'
    if option[1].end_tick!=hint['original_end_tick']:return False,'different_original_expiry'
    if option[1].first!=hint['original_first'] or option[1].suffix!=hint['original_suffix']:
        return False,'different_original_family'
    remaining=hint['original_controls'][index:]
    if remaining.shape!=inputs.shape or not np.array_equal(remaining,inputs):
        return False,'different_executable_remainder'
    return True,'matches_absolute_original_remainder'


def admit_hint(env,option,hint,required_end_tick):
    began=perf_counter();plan=hint['plan']
    detail=dict(valid=False,reason='unknown',source_tick=plan.tick,source_age_ticks=env.tick-plan.tick,
        extension_end_tick=plan.end_tick,required_end_tick=int(required_end_tick),
        original_end_tick=hint['original_end_tick'],persistent_certified=False,
        current_belief_rechecked=False,old_expiry_extended=False)
    matches,reason=matching_hint(hint,option,env.tick)
    if not matches:detail['reason']=reason
    elif plan.end_tick<required_end_tick:detail['reason']='insufficient_absolute_coverage'
    else:
        # Current full geometry is always recomputed; a previously positive
        # margin alone never admits a returned trajectory.
        check,path,inputs=plan.verify(env.safety,env.ego,env.current,env.belief)
        detail.update(valid=check['valid'],reason=check['reason'],current_belief_rechecked=True,
            check=check,remaining_intervals=plan.end_tick-env.tick)
        if check['valid']:
            assert len(inputs)==plan.end_tick-env.tick
            assert np.array_equal(inputs[:len(option[4])],option[4])
            assert np.array_equal(inputs[0],env.current)
    detail['admission_ms']=1000*(perf_counter()-began)
    return detail


def serialized_hint(hint):
    result={k:v for k,v in hint.items() if k!='plan'};p=hint['plan']
    result['plan']=dict(tick=p.tick,end_tick=p.end_tick,path=p.path,controls=p.controls,
        source=p.source,first=p.first,suffix=p.suffix)
    return result


class AsyncContinuationEnv(RefreshWallEnv):
    def __init__(self,cfg,parameters,entry_parameters,prefer_continuation=True,**kw):
        self.prefer_continuation=bool(prefer_continuation)
        super().__init__(cfg,parameters,entry_parameters,**kw)
        self.planner.close();self.planner=ContinuationPlanner(cfg,self)

    def reset(self,**kw):
        self.continuation_hints=[];self.continuation_batches=[];self.continuation_checks=[]
        return super().reset(**kw)

    def _record_message(self,result,channel,wait):
        super()._record_message(result,channel,wait)
        if channel=='candidate':
            self.search_jobs[-1]['continuation']=result.get('continuation')
            self.continuation_batches.append(dict(origin_tick=result['observation_tick'],
                received_at_tick=self.tick,discarded_after_episode=wait,
                continuation=result.get('continuation'),
                hints=[serialized_hint(h) for h in result.get('continuation_hints',[])]))
            if not wait:self.continuation_hints=result.get('continuation_hints',[])

    @contextmanager
    def decision_hook(self):
        previous=joint.choose
        def choose(env,options):
            selected,detail=previous(env,options);static=detail['selected_index']
            if len(options)<2:return selected,detail
            began=perf_counter();best=static;checks=[]
            required_end=max(o[1].end_tick for o in options)+self.safety.steps+1
            scores=np.asarray(detail['candidate_task_scores'])
            order=[static]+[int(i) for i in np.argsort(scores,kind='stable') if i!=static]
            for index in order:
                for hint in self.continuation_hints:
                    result=admit_hint(env,options[index],hint,required_end)
                    checks.append(dict(candidate=index,**result))
                    if result['valid']:best=index;break
                if best!=static or any(c['valid'] and c['candidate']==static for c in checks):break
            proposed=best
            if not self.prefer_continuation:best=static
            self.continuation_checks.append(dict(tick=self.tick,original_selected_index=static,
                suggested_index=proposed,selected_index=best,changed=best!=static,
                checked_hints=len(checks),checks=checks,required_absolute_end_tick=required_end,
                no_current_known_extension=not any(c['valid'] for c in checks),
                prefer_continuation=self.prefer_continuation,preference_only=True,
                extended_plan_dispatched=False,persistent_certified=False,
                measured_admission_ms=1000*(perf_counter()-began)))
            detail.update(selected_index=best,selected_kind=options[best][0],selected_first=options[best][1].first,
                selected_suffix=options[best][1].suffix,pre_extension_static_index=static,
                async_continuation_preference_changed=best!=static)
            return options[best],detail
        joint.choose=choose
        try:
            with super().decision_hook():yield
        finally:joint.choose=previous

    def decide(self,observation):
        self.continuation_checks=[]
        control,timing=super().decide(observation)
        timing.update(async_continuation_checks=self.continuation_checks,
            continuation_on_background_candidate_channel=True,
            persistent_continuation_certificate=False)
        return control,timing
