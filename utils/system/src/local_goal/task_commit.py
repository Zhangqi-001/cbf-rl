"""Matched nonlearning prefix-commitment controls for future value learning."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import window_chain as chain
from .task_recourse import PrefixBranchEnv,alternatives
from src.stage3e.execution import feedback as reference_feedback


class TaskCommitEnv(PrefixBranchEnv):
    mechanism='legacy_commit'

    def reset(self,**kwargs):
        self._task_choice=None
        return super().reset(**kwargs)

    def choose_feedback(self,safety,state,current,belief,mode,parameters):
        start=perf_counter()
        update=chain.initialize(safety,state,belief,parameters)
        forcing=bool(self.force_plan is not None and self.tick<self.force_until)
        choices=[] if forcing else alternatives(safety,state,current,belief,parameters)
        chosen=None
        if choices:
            key='legacy_cost' if self.mechanism=='legacy_commit' else 'terminal_turn_distance'
            chosen=min(choices,key=lambda x:(x[key],x['first_index']))
            self.set_branch(chosen['plan'],parameters['moving_prefix_ticks'])
            plan=chosen['plan']
            margins=safety.adjusted(plan.path[:,None],belief.tick)[:,0]
            result=dict(control=plan.controls[1].copy(),controls=plan.controls[1:].copy(),path=plan.path[1:].copy(),
                scope='selected_task_prefix_finite',finite=True,immediate_valid=True,
                static=float(margins[:,0].min()),full=float(margins.min()),immediate=float(margins[:9].min()),
                chosen=chosen['first_index'],branches=196)
            self._task_choice=dict(mechanism=self.mechanism,tick=self.tick,
                criterion=key,selected=chosen['name'],suffix=chosen['suffix'],
                alternatives=[{k:v for k,v in r.items() if k!='plan'} for r in choices],
                prefix_ticks=parameters['moving_prefix_ticks'],online_hidden_truth_used=False)
        else:
            # During a commitment, full bank recomputation cannot change the
            # requested prefix. Still retain the exact reference fallback if
            # revalidation of the stored plan fails under an updated support.
            result=reference_feedback(safety,state,current,belief)
            self._task_choice=None
        detail=dict(mode=self.mechanism,moving_prefix_ticks=parameters['moving_prefix_ticks'],library=14,
            original_finite_branches=-1,expanded_finite_branches=-1,
            eligible_prefixes=len(choices) if not forcing else -1,finite_pairs=-1,
            composition_checked=not forcing,composition_finite=chosen is not None,
            selected_first=chosen['name'] if chosen else None,
            selected_suffix=chosen['suffix'] if chosen else None,
            reference_fallback=not forcing and chosen is None,
            route_update=update,future_observations_assumed=False,
            online_hidden_truth_used=False,persistent_certified=False,
            fresh_bank_skipped_for_active_prefix=forcing)
        safety._chain_context=dict(tick=int(belief.tick),state=state.copy(),current=current.copy(),
            mode=self.mechanism,parameters=parameters,feedback=detail)
        result.update(chain=detail,compute_ms=1000*(perf_counter()-start))
        return result

    @contextmanager
    def retention_hooks(self):
        old=chain.feedback
        chain.feedback=self.choose_feedback
        try:
            with super().retention_hooks():
                yield
        finally:
            chain.feedback=old

    def decide(self,observation):
        start=perf_counter()
        control,timing=super().decide(observation)
        timing['task_selection']=self._task_choice
        timing['measured_controller_wall_ms']=1000*(perf_counter()-start)
        timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control,timing
