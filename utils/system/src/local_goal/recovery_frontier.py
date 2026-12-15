"""Finite-plan recovery interventions on the unchanged final dispatch hook.

Plans are proposed from lawful belief, checked against the current queue, and
rechecked at every dispatch. A retained suffix keeps its absolute expiry.
Original full-window counters stay separate from these finite-plan checks.
"""
from time import perf_counter

from .conditional_fallback import ConditionalFallbackEnv


class RecoveryFrontierEnv(ConditionalFallbackEnv):
    def reset(self, **kwargs):
        self.frontier_plan = None
        self.frontier_until = -1
        self.frontier_mode = None
        self.frontier_status = dict(requested=False, used=False)
        return super().reset(**kwargs)

    def set_frontier(self, plan, mode, prefix_ticks):
        assert plan.tick == self.tick and mode in ['prefix', 'retain']
        self.frontier_plan = plan
        self.frontier_mode = mode
        self.frontier_until = (self.tick+prefix_ticks if mode == 'prefix' else plan.end_tick-1)

    def before_final_schedule(self, selected, origin, timing, executor_ok):
        selected, origin = super().before_final_schedule(selected, origin, timing, executor_ok)
        self.frontier_status = dict(requested=False, used=False, persistent_certified=False)
        if self.frontier_plan is None or self.tick >= self.frontier_until:
            return selected, origin
        detail, path, inputs = self.frontier_plan.verify(self.safety, self.ego, self.current, self.belief)
        self.frontier_status = dict(detail, requested=True, used=False, mode=self.frontier_mode,
            intervention_end_tick=self.frontier_until, executor_ok=executor_ok,
            full_original_horizon_covered=bool(detail['valid'] and len(inputs)-1 >= self.safety.steps),
            online_hidden_truth_used=False, future_observations_assumed=False,
            selected_original_full_window=False)
        if not executor_ok or not detail['valid']:
            self.frontier_plan = None
            return selected, origin
        if timing['planner_accepted']:
            timing['frontier_superseded_reviewed_planner'] = True
            timing['planner_accepted'] = False
            self.nominal = self._nominal_before_decide.copy()
            self.safety.last_intent = self._intent_before_decide.copy()
        self._remainder_used = False
        self._remainder_status.update(used=False, superseded_by_frontier=True)
        timing['feedback_takeover'] = True
        self.frontier_status['used'] = True
        # This is our separately recorded absolute-plan remainder, not a new
        # original-feedback full backup. Avoid saving an unrelated original
        # feedback path as though it generated the intervention's command.
        return dict(control=inputs[1].copy(), controls=inputs[1:].copy(), path=path[1:].copy(),
            scope='recovery_frontier_revalidated_absolute_plan', finite=False, immediate_valid=True,
            static=detail['static'], full=detail['full'], immediate=detail['immediate']), self.tick

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        timing['recovery_frontier'] = self.frontier_status.copy()
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control, timing
