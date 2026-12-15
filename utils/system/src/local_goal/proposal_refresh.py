"""Regenerate a small returned maneuver family at the current lawful state.

This creates a NEW fully checked finite plan. It never re-dates an old path or
waives queue compatibility. The incoming worker result is only a family proposal.
All local regeneration work must count in an actual executor's deadline.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import joint_recourse as joint
from .adaptive_handoff import task_scores
from .event_service import ServiceEventEnv
from .event_value import EventWallEnv
from .intervention import candidate_bank,checked_plan
from .plan_retention import FinitePlan
from .window_chain import NAMES


class RefreshMixin:
    def __init__(self,*args,refresh_proposals=False,**kwargs):
        self.refresh_proposals=bool(refresh_proposals)
        self.refreshed_batches=set();self.refresh_checks=[]
        super().__init__(*args,**kwargs)

    def reset(self,**kwargs):
        self.refreshed_batches=set();self.refresh_checks=[]
        return super().reset(**kwargs)

    @contextmanager
    def search_hook(self):
        self.refresh_checks=[]
        with super().search_hook():
            previous=joint.checked_options
            def options(env):
                out=previous(env)
                if not self.refresh_proposals or out or self.search_source is None:return out
                source=int(self.search_source)
                if source in self.refreshed_batches:return out
                mismatched=[p for p in self.search_plans if p.first in NAMES and
                    any(c['check'].get('first')==p.first and c['check']['reason']=='queue_or_state_incompatible'
                        for c in self.search_checks if c['source_tick']==source)]
                if not mismatched:return out
                self.refreshed_batches.add(source);began=perf_counter()
                scores,_=task_scores(self,[p.path for p in mismatched],self.parameters['moving_prefix_ticks'])
                # Proposal priority uses only received paths and the lawful map.
                # At most three distinct first families; no outcome selection.
                ranked=sorted(zip(scores,mismatched),key=lambda a:(a[0],NAMES.index(a[1].first)))
                selected=[]
                for _,p in ranked:
                    if p.first not in [q.first for q in selected]:selected.append(p)
                    if len(selected)==3:break
                pack=candidate_bank(self,self.parameters,full=False)
                checks=[]
                for stale in selected:
                    index=NAMES.index(stale.first)
                    new=checked_plan(self,pack,index,self.parameters)
                    if new is None:
                        checks.append(dict(first=stale.first,valid=False,reason='no_current_finite_suffix'));continue
                    # Keep newly computed controls/path and current creation
                    # time. This is not the old contract with a later expiry.
                    plan=FinitePlan(new.tick,new.path.copy(),new.controls.copy(),
                        'regenerated_proposal',new.first,new.suffix)
                    check,path,inputs=plan.verify(self.safety,self.ego,self.current,self.belief)
                    assert plan.tick==self.tick
                    assert np.array_equal(plan.path[0],self.ego)
                    assert np.array_equal(inputs[0],self.current) if inputs is not None else not check['valid']
                    checks.append(dict(first=plan.first,suffix=plan.suffix,valid=check['valid'],
                        reason=check['reason'],check=check,created_tick=plan.tick,end_tick=plan.end_tick))
                    if check['valid']:out.append(('new',plan,check,path,inputs,index))
                self.refresh_checks.append(dict(tick=self.tick,received_source_tick=source,
                    received_candidate_age=self.tick-source,old_options_compatible=0,
                    proposed_families=[p.first for p in selected],checks=checks,new_valid_options=len(out),
                    measured_regeneration_ms=1000*(perf_counter()-began),
                    new_contract_not_extended_old_certificate=True,online_hidden_truth_used=False,
                    persistent_certified=False))
                return out
            joint.checked_options=options
            try:yield
            finally:joint.checked_options=previous

    def decide(self,observation):
        self.refresh_checks=[]
        control,timing=super().decide(observation)
        timing.update(proposal_refresh_enabled=self.refresh_proposals,proposal_refresh_checks=self.refresh_checks,
            regenerated_contract_active=bool(self.handoff_enabled and self.handoff_plan is not None
                and self.handoff_plan.source=='regenerated_proposal'))
        return control,timing


class RefreshModelEnv(RefreshMixin,ServiceEventEnv):
    pass


class RefreshWallEnv(RefreshMixin,EventWallEnv):
    pass
