"""Keep the original seven-law fallback while proposing fourteen goal laws.

This targeted adjustment follows the expanded fallback's observed regression.
The original model experiment stays frozen under its own source snapshot.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import mobile_admission as mobile
from src.stage3e.execution import feedback as reference_feedback
from src.stage2.safety import SCALE


class PreserveReferenceMixin:
    @contextmanager
    def mobile_hooks(self):
        # Like the preserved executor's other scoped hooks, this runs in one
        # controller thread per process. Goal proposal and verifier stay exact.
        original = mobile.expanded_feedback
        mobile.expanded_feedback = lambda v: reference_feedback(v.safety, v.ego, v.current, v.belief)
        try:
            with super().mobile_hooks():
                yield
        finally:
            mobile.expanded_feedback = original


class PreservedQueueEnv(PreserveReferenceMixin, mobile.MobileQueueEnv):
    pass


class PreservedWallEnv(PreserveReferenceMixin, mobile.MobileWallEnv):
    def decide(self, observation):
        started = perf_counter()
        old_nominal, old_intent = self.nominal.copy(), self.safety.last_intent.copy()
        control, timing = super().decide(observation)
        c = self.cfg
        cutoff = (self.tick+1)*c['dt']-c['sub_dt']
        done = perf_counter()-self.wall_started
        # Include the new wrapper/retention work in the FINAL dispatch check.
        # A result computed or prepared late cannot reserve a future input.
        if done > cutoff:
            self.scheduled.update(control=self.current.copy(),
                scope='mobile_outer_deadline_hold', observation_tick=self.current_observation_tick,
                meta=self.current_meta)
            timing.update(planner_accepted=False, feedback_takeover=False,
                executor_deadline_miss=True, continuation_scope='mobile_outer_deadline_hold',
                selected_finite=False, selected_immediate=False,
                selected_margins=dict(static=-100., full=-100., immediate=-100.),
                scheduled_action=self.current.tolist(), mobile_outer_deadline_rejection=True)
            timing['mobile_admission']['dispatched'] = False
            self.mobile_plan = None
            self.nominal, self.safety.last_intent = old_nominal, old_intent
            self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
            self.last_status = dict(backup_used=True, backup_failure=True)
        done = perf_counter()
        timing.update(actual_dispatch_s=done-self.wall_started,
            measured_complete_chain_wall_ms=self.observe_ms+1000*(done-started),
            wall_executor_service_ms=self.observe_ms+1000*(done-started),
            final_deadline_includes_mobile_wrapper=True,
            preserved_reference_feedback_branches=7)
        return control, timing
