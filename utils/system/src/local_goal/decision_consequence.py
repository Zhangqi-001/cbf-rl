"""Queue/history-conditioned consequences of a concrete dispatch decision.

The frozen finite checks and selector still run. This module can observe,
force one offline choice, or supply an array-only learned choice. It cannot
modify a committed interval or turn a prediction into a safety certificate.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import joint_recourse as original
from .conditional_fallback import LAGS
from .intervention import context
from .window_chain import NAMES
from src.stage2.safety import SCALE


SAMPLES = (1, 5, 11, 21, 36, 47, 56)
STATE_DIM = 96+97*len(LAGS)+4
DESCRIPTOR_DIM = 3+2*len(NAMES)+12+8*len(SAMPLES)
QUEUE_STATE = list(range(72,96))
for lag in range(len(LAGS)):
    QUEUE_STATE.extend(range(96+97*lag+72,96+97*lag+96))
QUEUE_STATE.extend(range(STATE_DIM-3,STATE_DIM))
QUEUE_DESCRIPTOR = list(range(3+2*len(NAMES),3+2*len(NAMES)+3))


class LawfulDecisionView:
    allowed = {'ego','current','cfg','tick','scheduled','current_observation_tick',
        'nominal','last_timing','current_meta','belief','pending','observe_cached',
        'lawful_history','handoff_enabled','handoff_min_until','handoff_plan',
        'safety','navigator','parameters'}

    def __init__(self, env):
        object.__setattr__(self,'_env',env)

    def __getattribute__(self,name):
        if name not in LawfulDecisionView.allowed:
            raise AssertionError(f'Non-lawful decision feature: {name}')
        return getattr(object.__getattribute__(self,'_env'),name)


def features(env, options):
    """Current lawful contexts and own checked paths; no rollout observations."""
    histories = dict(env.lawful_history)
    temporal = []
    for lag in LAGS:
        history = histories.get(env.tick-lag)
        temporal.extend(np.zeros(96) if history is None else history)
        temporal.append(float(history is not None))
    active = bool(env.handoff_enabled)
    extra = [float(active),
        np.clip((env.handoff_min_until-env.tick)/10,0,1) if active else 0.,
        np.clip((env.tick-env.handoff_plan.tick)/56,0,1) if active else 0.,
        np.clip((env.handoff_plan.end_tick-env.tick)/56,0,1) if active else 0.]
    x = np.r_[context(env),temporal,extra].astype(np.float32)
    length = max(len(o[3]) for o in options)
    padded = np.stack([np.asarray([o[3][min(i,len(o[3])-1)] for i in range(length)])
                       for o in options],axis=1)
    margins = env.safety.adjusted(padded,env.belief.tick)
    result = []
    for a,(kind,plan,check,path,inputs,first) in enumerate(options):
        family = np.zeros(len(NAMES))
        suffix = np.zeros(len(NAMES))
        if plan.first in NAMES:
            family[NAMES.index(plan.first)] = 1.
        if plan.suffix in NAMES:
            suffix[NAMES.index(plan.suffix)] = 1.
        kind_code = np.eye(3)[['original','retained','new'].index(kind)]
        waypoint = env.navigator.waypoint(path[-1,:2])-path[-1,:2]
        angle = (np.arctan2(waypoint[1],waypoint[0])-path[-1,2]+np.pi)%(2*np.pi)-np.pi
        info = [len(inputs)/56,(env.tick-plan.tick)/56,
            max(0,env.handoff_min_until-env.tick)/10 if active else 0.,
            check['full']/3,check['static']/3,check['immediate']/3,
            env.navigator.distance(path[-1,:2])[0]/30,angle/np.pi,
            *list(inputs[1]/SCALE),
            np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()/10,
            path[-1,3]/env.cfg['vmax']]
        samples = []
        for tick in SAMPLES:
            q = min(tick,len(path)-1)
            delta = path[q,:2]-env.ego[:2]
            theta = env.ego[2]
            mm = margins[min(tick,length-1),a]
            samples.extend([(np.cos(theta)*delta[0]+np.sin(theta)*delta[1])/4,
                (-np.sin(theta)*delta[0]+np.cos(theta)*delta[1])/4,
                np.sin(path[q,2]-theta),np.cos(path[q,2]-theta),
                path[q,3]/env.cfg['vmax'],mm[0]/3,mm[1]/3,float(tick<len(path))])
        result.append(np.clip(np.r_[kind_code,family,suffix,info,samples],-1,1))
    d = np.asarray(result,np.float32)
    assert x.shape == (STATE_DIM,) and d.shape == (len(options),DESCRIPTOR_DIM)
    assert np.isfinite(x).all() and np.isfinite(d).all()
    return x,d


def specification(option):
    kind,plan,check,path,inputs,first = option
    return dict(kind=kind,first=plan.first,suffix=plan.suffix,first_index=first,
        created_tick=plan.tick,end_tick=plan.end_tick,check=check,
        path=np.asarray(path).tolist(),controls=np.asarray(inputs).tolist())


class ConsequenceEnv(original.JointRecourseEnv):
    probe_ticks = ()
    force_decision = None
    consequence_selector = None
    selector_requires_new_candidate = False

    def reset(self,**kwargs):
        self.decision_event = None
        self.force_consumed = False
        return super().reset(**kwargs)

    @contextmanager
    def decision_hook(self):
        previous = original.choose

        def choose(env,options):
            default,details = previous(env,options)
            phase = 'handoff' if env.handoff_enabled else 'entry'
            force = (self.force_decision is not None and
                     (env.tick,phase)==tuple(self.force_decision[:2]))
            learned = self.consequence_selector is not None and (not self.selector_requires_new_candidate
                or any(option[0]=='new' for option in options))
            capture = env.tick in self.probe_ticks or force or learned
            if not capture:
                return default,details
            began = perf_counter()
            x,d = features(LawfulDecisionView(env),options)
            feature_ms = 1000*(perf_counter()-began)
            original_index = next((i for i,o in enumerate(options) if o[0]=='original'),None)
            best = details['selected_index']
            static_index = best
            inference_ms = 0.
            if force:
                assert not self.force_consumed
                best = int(self.force_decision[2])
                assert 0 <= best < len(options)
                self.force_consumed = True
            elif learned and original_index is not None and len(options)>1:
                start = perf_counter()
                best = int(self.consequence_selector(x,d,original_index,best))
                inference_ms = 1000*(perf_counter()-start)
                assert 0 <= best < len(options)
            details.update(selected_index=best,selected_kind=options[best][0],
                selected_first=options[best][1].first,selected_suffix=options[best][1].suffix)
            self.decision_event = dict(tick=env.tick,phase=phase,x=x.tolist(),descriptors=d.tolist(),
                original_index=original_index,static_index=static_index,
                selected_index=best,forced_offline_choice=force,feature_ms=feature_ms,
                inference_ms=inference_ms,options=[specification(o) for o in options],
                online_hidden_truth_used=False,future_observations_assumed=False,
                hypothetical_after_plan_dwell_is_not_a_safety_check=True,persistent_certified=False)
            return options[best],details

        original.choose = choose
        try:
            yield
        finally:
            original.choose = previous

    def before_final_schedule(self,selected,origin,timing,executor_ok):
        self.decision_event = None
        with self.decision_hook():
            return super().before_final_schedule(selected,origin,timing,executor_ok)

    def decide(self,observation):
        start = perf_counter()
        control,timing = super().decide(observation)
        timing['decision_consequence'] = self.decision_event
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-start)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control,timing
