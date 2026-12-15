"""Outcome-free entry into the checked finite-plan handoff mechanism.

This runs at the already reviewed pre-dispatch hook. It cannot replace the
currently committed interval, change the common service clock, or inspect
the evaluator target. ConditionalFallbackEnv is called exactly once.
"""
from time import perf_counter

import numpy as np

from .adaptive_handoff import task_scores
from .adaptive_handoff_fast import FastAdaptiveHandoffEnv, construct_batch
from .conditional_fallback import ConditionalFallbackEnv
from .intervention import candidate_bank, checked_plan
from .recovery_frontier import RecoveryFrontierEnv


class EntryMixin:
    entry_method = None
    parameters = None
    entry_parameters = None

    def reset(self, **kwargs):
        self.entry_moved = False
        self.entry_rest_ticks = 0
        self.entry_detection_seen = False
        self.entry_detection_pending = False
        self.entry_last_search = -1000000
        self.entry_cooldown_until = -1
        self.entry_previous_active = False
        self.entry_detail = dict(searched=False, selected=False)
        return super().reset(**kwargs)

    def entry_active(self):
        if self.entry_method == 'adaptive_replan':
            return self.handoff_enabled
        if self.entry_method in ['entry_prefix', 'entry_retain']:
            return self.frontier_plan is not None and self.tick < self.frontier_until
        return False

    def before_final_schedule(self, selected, origin, timing, executor_ok):
        began = perf_counter()
        state, committed_input = self.ego.copy(), self.current.copy()
        h = self.parameters['moving_prefix_ticks']
        threshold = self.entry_parameters['near_rest_mps']
        if state[3] >= threshold:
            self.entry_moved = True
            self.entry_rest_ticks = 0
        elif self.entry_moved:
            self.entry_rest_ticks += 1
        detected = bool(self.belief.detected_ever)
        new_detection = detected and not self.entry_detection_seen
        if new_detection:
            self.entry_detection_pending = True
        self.entry_detection_seen = detected
        active = self.entry_active()
        if self.entry_previous_active and not active:
            self.entry_cooldown_until = self.tick+h
            self.entry_rest_ticks = 0
        detail = dict(tick=self.tick, method=self.entry_method, searched=False,
            selected=False, new_lawful_detection=new_detection,
            detection_pending=self.entry_detection_pending, moved=self.entry_moved,
            near_rest_ticks=self.entry_rest_ticks, near_rest_threshold_mps=threshold,
            cooldown_until=self.entry_cooldown_until, active_before=active,
            executor_ok=bool(executor_ok), online_hidden_truth_used=False,
            future_observations_assumed=False, persistent_certified=False,
            candidate_build_ms=0.)
        trigger = self.entry_detection_pending or self.entry_rest_ticks >= h
        can_search = (self.entry_method != 'detected_rule' and not active and trigger
            and executor_ok and self.tick >= self.entry_cooldown_until
            and self.tick-self.entry_last_search >= h)
        if can_search:
            self.entry_last_search = self.tick
            search_began = perf_counter()
            packed = candidate_bank(self, self.parameters, full=True)
            candidates = construct_batch(self, packed, self.parameters, checked_plan)
            options = []
            for first, plan in candidates.items():
                check, path, inputs = plan.verify(self.safety, self.ego, self.current, self.belief)
                if check['valid']:
                    options.append((first, plan, check, path))
            detail.update(searched=True, trigger=('first_detection_latch'
                if self.entry_detection_pending else 'moved_then_near_rest'),
                lawful_first_families=len(options))
            if options:
                values, q = task_scores(self, [o[3] for o in options], h)
                best = int(np.argmin(values))
                first, plan, check, path = options[best]
                detail.update(selected=True, selected_first_index=first,
                    selected_first=plan.first, selected_suffix=plan.suffix,
                    comparison_horizon=q, task_scores=values.tolist(),
                    first_indices=[o[0] for o in options], selected_check=check,
                    selected_path=path.tolist(), selected_controls=plan.controls.tolist())
                if self.entry_method == 'adaptive_replan':
                    self.set_handoff(plan, 'adaptive_replan')
                else:
                    self.set_frontier(plan, 'prefix' if self.entry_method == 'entry_prefix'
                        else 'retain', h)
                self.entry_detection_pending = False
                self.entry_rest_ticks = 0
            detail['candidate_build_ms'] = 1000*(perf_counter()-search_began)
        # One inherited hook call: no double history append or duplicate
        # release-selector event. The selected input is for the next boundary.
        selected, origin = super().before_final_schedule(selected, origin, timing, executor_ok)
        now_active = self.entry_active()
        if (active or detail['selected']) and not now_active:
            self.entry_cooldown_until = self.tick+h
            self.entry_rest_ticks = 0
        self.entry_previous_active = now_active
        assert np.array_equal(state, self.ego)
        assert np.array_equal(committed_input, self.current)
        assert sum(tick == self.tick for tick, _ in self.lawful_history) == 1
        detail.update(active_after=now_active, hook_ms=1000*(perf_counter()-began),
            committed_input_unchanged=True, conditional_history_appends=1)
        self.entry_detail = detail
        return selected, origin

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        timing['adaptive_entry'] = self.entry_detail.copy()
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = (
            timing['measured_controller_wall_ms']+timing['measured_observation_ms'])
        return control, timing


class DetectedEntryEnv(EntryMixin, ConditionalFallbackEnv):
    pass


class FixedEntryEnv(EntryMixin, RecoveryFrontierEnv):
    pass


class AdaptiveEntryEnv(EntryMixin, FastAdaptiveHandoffEnv):
    pass
