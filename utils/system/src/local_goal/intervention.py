"""Optional executable-prefix intervention on the exact original feedback law.

No-op uses LocalEnv directly. A finite intervention cannot replace a committed
input, bypass a deadline, or survive an incompatible queue / failed recheck.
The value model is a decision aid, not a safety certificate.
"""
from contextlib import contextmanager
import copy
from time import perf_counter

import numpy as np

from .env import LocalEnv
from .plan_retention import FinitePlan
from .task_recourse import FrozenController,wrap
from .window_chain import initialize,bank,composed,NAMES
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction


DESCRIPTOR_DIM=29


def committed(env):
    if env.scheduled is not None:
        diff=env.ego-env.scheduled['predicted_state']
        diff[2]=wrap(diff[2])
        if np.abs(diff).max()<=env.cfg['stage3e_state_tolerance']:
            return env.scheduled['control'].copy()
    return env.current.copy()


def context(env):
    """72 lawful observations plus 24 causal, pre-boundary queue fields."""
    c=env.cfg
    u=committed(env)
    lead=prediction(env.ego,[u],c)[-1]
    d=lead[:2]-env.ego[:2]
    th=env.ego[2]
    body=[np.cos(th)*d[0]+np.sin(th)*d[1],-np.sin(th)*d[0]+np.cos(th)*d[1]]
    old=env.last_timing or {}
    request=old.get('proposal_request',[0.,0.])
    queue=np.r_[u/SCALE,body,np.sin(lead[2]-th),np.cos(lead[2]-th),lead[3]/c['vmax'],
        env.nominal/SCALE,env.current/SCALE,
        min(1.,(env.tick-env.current_observation_tick)/10),
        float((getattr(env,'current_meta',None) or {}).get('source')=='feedback'),
        min(1.,len(env.belief.active)/500),float(env.belief.detected_ever),env.belief.phase(),
        0. if env.pending is None else np.clip((env.pending['apply_tick']-env.tick)/10,-1,1),
        min(1.,old.get('planner_roundtrip_ms',0)/300),min(1.,old.get('executor_ms',0)/100),
        request,float(old.get('selected_finite',False)),env.tick/c['max_steps'],float(env.scheduled is not None)]
    assert len(queue)==24
    x=np.clip(np.r_[env.observe_cached,queue],-1,1).astype(np.float32)
    assert x.shape==(96,)
    return x


def candidate_bank(env,parameters,full=False):
    """14 short physical prefixes; optional offline 14x14 suffix labels.

Work on an independent safety copy, so generating options cannot alter no-op
feedback, its lookout, or its cached intent. No evaluator target is accessed.
"""
    state=env.ego.copy()
    current=committed(env)
    safety=copy.deepcopy(env.safety,{id(env.map):env.map,id(env.navigator):env.navigator})
    initialize(safety,state,env.belief,parameters)
    lead=prediction(state,[current],env.cfg)[-1]
    p,u=bank(safety,lead[None],current[None])
    p,u=p[:,0],u[:,0]
    h=parameters['moving_prefix_ticks']
    short=np.concatenate([np.broadcast_to(state,(1,len(NAMES),4)),p[:h+1]])
    margins=safety.adjusted(short,env.belief.tick).min(0)
    distance=float(env.navigator.distance(lead[:2])[0])
    costs=env.navigator.distance(p[12,:,:2])+.15*np.linalg.norm((u[0]-current)/SCALE,axis=1)
    descriptions=[]
    descriptors=[]
    for a,name in enumerate(NAMES):
        terminal=p[h,a]
        delta=terminal[:2]-state[:2]
        th=state[2]
        waypoint=env.navigator.waypoint(terminal[:2])-terminal[:2]
        turn=abs(wrap(np.arctan2(waypoint[1],waypoint[0])-terminal[2]))
        route_distance=float(env.navigator.distance(terminal[:2])[0])
        travel=float(np.linalg.norm(np.diff(p[:h+1,a,:2],axis=0),axis=1).sum())
        d=np.r_[np.eye(len(NAMES))[a],u[0,a]/SCALE,u[h-1,a]/SCALE,
            np.array([np.cos(th)*delta[0]+np.sin(th)*delta[1],-np.sin(th)*delta[0]+np.cos(th)*delta[1]])/3,
            np.sin(terminal[2]-th),np.cos(terminal[2]-th),terminal[3]/env.cfg['vmax'],
            (distance-route_distance)/4,travel/4,
            np.array([np.cos(terminal[2])*waypoint[0]+np.sin(terminal[2])*waypoint[1],
                -np.sin(terminal[2])*waypoint[0]+np.cos(terminal[2])*waypoint[1]])/4,margins[a]/3]
        assert len(d)==DESCRIPTOR_DIM
        descriptors.append(np.clip(d,-1,1))
        descriptions.append(dict(name=name,first_index=a,legacy_cost=float(costs[a]),
            prefix_progress=distance-route_distance,prefix_travel=travel,
            prefix_turn_distance=route_distance+turn/env.cfg['kmax'],
            prefix_finite=bool(margins[a].min()>=-1e-6)))
    pack=composed(safety,state,current,env.belief,p[:h+1],u[:h]) if full else None
    return dict(safety=safety,state=state,current=current,tick=env.tick,path=p,controls=u,
        descriptors=np.asarray(descriptors,np.float32),descriptions=descriptions,pack=pack)


def checked_plan(env,pack,first,parameters):
    """At deployment, check only the chosen prefix with 14 suffixes."""
    h=parameters['moving_prefix_ticks']
    bank_pack=pack['pack']
    if bank_pack is None:
        bank_pack=composed(pack['safety'],pack['state'],pack['current'],env.belief,
            pack['path'][:h+1,first:first+1],pack['controls'][:h,first:first+1])
        index=0
    else:
        index=first
    good=np.flatnonzero(bank_pack['finite'][index])
    if not len(good):
        return None
    suffix_cost=env.navigator.distance(bank_pack['path'][12,index,:,:2])-.01*bank_pack['full'][index]
    b=int(good[np.argmin(suffix_cost[good])])
    path=bank_pack['whole'][:,index,b].copy()
    controls=np.concatenate([pack['current'][None],pack['controls'][:h,first],bank_pack['controls'][:,index,b]])
    return FinitePlan(env.tick,path,controls,'optional_intervention',NAMES[first],NAMES[b])


def diagnostic_subset(pack):
    # Identical cheap proposal set offline and online; suffix validity cannot
    # silently give the offline selector extra candidates or future labels.
    legal=[i for i,r in enumerate(pack['descriptions']) if r['prefix_finite']]
    if not len(legal):
        return []
    rows=pack['descriptions']
    ids=[]
    # Same outcome-free rules in every split, bounded to three interventions.
    for key,sign in [('legacy_cost',1),('prefix_turn_distance',1),('prefix_progress',-1)]:
        i=int(min(legal,key=lambda a:(sign*rows[a][key],int(a))))
        if i not in ids:
            ids.append(i)
    if len(ids)<3:
        remaining=[int(i) for i in legal if i not in ids]
        # Coverage of other legal directions depends only on the lawful tick.
        remaining.sort(key=lambda a:(a-pack['tick'])%len(NAMES))
        ids.extend(remaining[:3-len(ids)])
    return ids


def clone(env):
    shared=[env.callback.model,env.cfg,env.map,env.graph,env.navigator,env.delay_script]
    if env.intervention_selector is not None:
        shared.append(env.intervention_selector)
    result=copy.deepcopy(env,{id(x):x for x in shared})
    result.callback.env=result
    assert result.planner.owner is result and result.planner.callback is result.callback
    return result


class InterventionEnv(LocalEnv):
    parameters=None

    def __init__(self,*args,selector=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.intervention_selector=selector

    def reset(self,**kwargs):
        self.force_plan=None
        self.force_until=-1
        self.choice_until=0
        return super().reset(**kwargs)

    def set_branch(self,plan):
        assert plan.tick==self.tick
        self.force_plan=plan
        self.force_until=self.tick+self.parameters['moving_prefix_ticks']

    @contextmanager
    def intervention_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        old_feedback,old_checked=clock.feedback,clock.checked
        self._force_active=False
        self._force_status=dict(requested=False,used=False,reason='not_requested')

        def feedback(safety,state,current,belief):
            started=perf_counter()
            result=old_feedback(safety,state,current,belief)
            if self.force_plan is not None and self.tick<self.force_until:
                detail,path,inputs=self.force_plan.verify(safety,state,current,belief)
                self._force_status=dict(detail,requested=True,used=False,
                    original_start_tick=self.force_plan.tick,prefix_until_tick=self.force_until)
                if detail['valid']:
                    self._force_active=True
                    result=dict(control=inputs[1].copy(),controls=inputs[1:].copy(),path=path[1:].copy(),
                        scope='optional_prefix_revalidated_finite_remainder',finite=True,immediate_valid=True,
                        static=detail['static'],full=detail['full'],immediate=detail['immediate'])
                else:
                    self.force_plan=None
            result['compute_ms']=1000*(perf_counter()-started)
            return result

        def checked(safety,path,controls,belief):
            result=old_checked(safety,path,controls,belief)
            if self._force_active:
                result.update(task_prefix_gate=True,finite=False,immediate_valid=False)
            return result

        clock.feedback,clock.checked=feedback,checked
        try:
            yield
        finally:
            clock.feedback,clock.checked=old_feedback,old_checked

    def decide(self,observation):
        began=perf_counter()
        choice=None
        if self.intervention_selector is not None and self.tick>=self.choice_until:
            choice=self.intervention_selector.choose(self)
            self.choice_until=self.tick+self.parameters['moving_prefix_ticks']
        with self.intervention_hooks():
            control,timing=super().decide(observation)
        used=bool(self._force_active and not timing['executor_deadline_miss'])
        timing['task_prefix']=dict(self._force_status,used=used,persistent_certified=False)
        if used:
            assert not timing['planner_accepted']
            assert np.max(abs(np.asarray(self._force_status['next_input'])-timing['scheduled_action']))<1e-8
        if timing['executor_deadline_miss']:
            self.force_plan=None
        timing['intervention_choice']=choice
        timing['measured_controller_wall_ms']=1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control,timing
