"""Prefer an additional finite continuation when the current library has one.

No extension is an UNKNOWN under this conservative no-new-observation model,
not a collision label. All dispatched options retain the original finite checks.
An extra window remains finite and is never a persistent safety certificate.
"""
import copy
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import joint_recourse as joint
from .proposal_refresh import RefreshModelEnv
from .window_chain import initialize,bank,NAMES
from src.stage3e.execution import propagated,prediction


def terminal_extensions(env,option):
    p=np.asarray(option[3]);u=np.asarray(option[4]);tick=env.tick+len(u)
    future=propagated(env.belief,tick)
    safety=copy.deepcopy(env.safety,{id(env.map):env.map,id(env.navigator):env.navigator})
    initialize(safety,p[-1],future,env.parameters)
    lead=prediction(p[-1],[u[-1]],env.cfg)[-1]
    suffix,controls=bank(safety,lead[None],u[-1:])
    suffix=suffix[:,0];controls=controls[:,0]
    whole=np.concatenate([np.broadcast_to(p[:,None],(len(p),len(NAMES),4)),suffix])
    inputs=np.concatenate([np.broadcast_to(u[:,None],(len(u),len(NAMES),2)),
        np.broadcast_to(u[-1],(1,len(NAMES),2)),controls])
    assert len(whole)==len(inputs)+1
    rates=np.asarray([env.cfg['a_rate'],env.cfg['k_rate']])*env.cfg['dt']
    rate_error=np.max(abs(np.diff(inputs,axis=0))-rates,axis=(0,2))
    bounds=(inputs[:,:,0].min(0)>=env.cfg['amin']-1e-8)&(inputs[:,:,0].max(0)<=env.cfg['amax']+1e-8)&(abs(inputs[:,:,1]).max(0)<=env.cfg['kmax']+1e-8)
    # Whole-path check uses only today's belief; endpoint propagation is used
    # to construct routes, with no hypothetical future sensor pruning.
    margins=env.safety.adjusted(whole,env.belief.tick)
    rest=(whole[-1,:,3]==0)&(inputs[-1,:,0]<=0)
    full=margins.min(axis=(0,2));valid=(full>=-1e-6)&rest&bounds&(rate_error<=1e-8)
    return dict(original_end_tick=option[1].end_tick,extension_end_tick=env.tick+len(inputs),
        valid_extensions=int(valid.sum()),best_extension_margin=float(np.max(np.where(rest&bounds&(rate_error<=1e-8),full,-np.inf))),
        valid_families=[NAMES[i] for i in np.flatnonzero(valid)],
        source_belief_whole_path=True,future_observations_assumed=False,
        online_hidden_truth_used=False,persistent_certified=False)


class TerminalExtensionMixin:
    def __init__(self,*args,prefer_terminal_extension=True,**kwargs):
        self.prefer_terminal_extension=prefer_terminal_extension
        self.extension_checks=[]
        super().__init__(*args,**kwargs)

    @contextmanager
    def decision_hook(self):
        previous=joint.choose
        def choose(env,options):
            selected,detail=previous(env,options)
            if not self.prefer_terminal_extension or len(options)<2:return selected,detail
            began=perf_counter();static=detail['selected_index'];best=static;checks=[]
            # If the static winner extends, leave it unchanged. Otherwise
            # check alternatives in the unchanged task-score/tie ordering.
            values=np.asarray(detail['candidate_task_scores'])
            order=[static]+[int(i) for i in np.argsort(values,kind='stable') if i!=static]
            for i in order:
                check=terminal_extensions(env,options[i]);checks.append(dict(candidate=i,**check))
                if check['valid_extensions']:
                    best=i;break
            changed=best!=static
            self.extension_checks.append(dict(tick=self.tick,original_selected_index=static,
                selected_index=best,changed=changed,checked_candidates=len(checks),checks=checks,
                no_known_extension=not any(c['valid_extensions'] for c in checks),
                measured_extension_ms=1000*(perf_counter()-began),
                extended_plan_dispatched=False,preference_only=True,persistent_certified=False))
            detail.update(selected_index=best,selected_kind=options[best][0],selected_first=options[best][1].first,
                selected_suffix=options[best][1].suffix,pre_extension_static_index=static,
                terminal_extension_preference_changed=changed)
            return options[best],detail
        joint.choose=choose
        try:
            with super().decision_hook():yield
        finally:joint.choose=previous

    def decide(self,observation):
        self.extension_checks=[]
        control,timing=super().decide(observation)
        timing['terminal_extension_checks']=self.extension_checks
        timing['terminal_extension_preference']=self.prefer_terminal_extension
        timing['extra_window_is_persistent_certificate']=False
        return control,timing


class TerminalExtensionModelEnv(TerminalExtensionMixin,RefreshModelEnv):
    pass
