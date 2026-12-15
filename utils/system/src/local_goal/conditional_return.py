"""Own a static return path while checking each short window with new sensing."""
from time import perf_counter

import numpy as np

from .path_braking_recourse import PrefixPlan


class ConditionalReturnPlan(PrefixPlan):
    window = 2

    def verify(self, safety, state, current, belief):
        index = int(belief.tick) - self.tick
        end = min(len(self.controls), max(0, index) + self.window + 1)
        local = PrefixPlan(self.tick, self.path[:end + 1], self.controls[:end], self.source, self.first)
        detail, path, inputs = local.verify(safety, state, current, belief)
        detail.update(finite_scope='renewed_observation_window', persistent_certified=False,
            full_return_end_tick=self.end_tick, return_window_intervals=self.window,
            actual_received_belief_used=True, future_observations_assumed=False)
        return detail, path, inputs


class ConditionalReturnMixin:
    def contract_ready(self):
        if getattr(self, 'observed_feedback_only', False) and self.belief.detected_ever:
            # Continue the actual observation-conditioned feedback policy. An
            # old outcome head must not erase the task route on this protocol.
            return False
        # Before detection this protocol uses its optional return adviser. The
        # preserved detected-controller critic becomes eligible on observation.
        if not self.belief.detected_ever and self.anticipatory_phase != 'early':
            return False
        return super().contract_ready()

    def decide(self, observation):
        began = perf_counter()
        plan = self.prefix_plan
        active = isinstance(plan, ConditionalReturnPlan) and self.tick < self.prefix_until
        detail = dict(active=active, original_deadline_retained=True, persistent_certified=False)
        if active and self.belief.detected_ever:
            # This is the no-detection branch. A positive observation changes
            # the controller contract immediately, before its short window fails.
            self.prefix_plan = None
            self.prefix_until = self.contract_until = self.tick
            detail['positive_observation_handoff'] = True
            active = False
        if active:
            if not hasattr(self, '_return_controller_flags') or self._return_controller_flags is None:
                self._return_controller_flags = (self.rolling_detected, self.online_event_driven)
            current = self.current
            if self.scheduled is not None:
                error = self.ego - self.scheduled['predicted_state']
                error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
                if abs(error).max() <= self.cfg['stage3e_state_tolerance']:
                    current = self.scheduled['control']
            self.safety.prepare(self.belief, self.map)
            check, _, _ = plan.verify(self.safety, self.ego, current, self.belief)
            detail['check'] = check
            if check['valid']:
                self.rolling_detected = self.online_event_driven = False
                self.online_next = max(self.online_next, self.prefix_until)
            else:
                self.prefix_plan = None
                self.prefix_until = self.tick
                self.contract_until = self.tick
                detail['return_rejected_by_current_observation'] = True
                active = False
        if not active and getattr(self, '_return_controller_flags', None) is not None:
            self.rolling_detected, self.online_event_driven = self._return_controller_flags
            self._return_controller_flags = None
            self.online_next = self.tick
            detail['handed_back_to_preserved_controller'] = True
        sensor_ms = self.observe_ms
        self.observe_ms += 1000 * (perf_counter() - began)
        try:
            control, timing = super().decide(observation)
        finally:
            self.observe_ms = sensor_ms
        timing['conditional_return'] = detail
        return control, timing
