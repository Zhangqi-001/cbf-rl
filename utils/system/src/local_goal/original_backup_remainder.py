"""Reuse an actually selected original backup until its fixed absolute expiry.

This does not extend the terminal guarantee or relabel a shrinking remainder
as a fresh full-horizon backup. All original dynamics and queue checks remain.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .plan_retention import FinitePlan
from .static_braking_guard import StaticBrakingGuardEnv


class OriginalBackupRemainderEnv(StaticBrakingGuardEnv):
    def reset(self, **kwargs):
        self.original_backup = None
        return super().reset(**kwargs)

    @contextmanager
    def guard(self):
        import src.stage4a_verification.controlled_clock as clock
        with super().guard():
            old_feedback, old_checked = clock.feedback, clock.checked
            self._remainder_used = False
            self._remainder_status = dict(checked=False, used=False, scheduled=False,
                persistent_certified=False, fresh_full_horizon=False)

            def feedback(safety, state, current, belief):
                began = perf_counter()
                result = old_feedback(safety, state, current, belief)
                self._fresh_feedback = result
                self._remainder_status.update(original_feedback_finite=bool(result['finite']),
                    original_scope=result['scope'], original_control=result['control'].tolist())
                if not result['finite'] and self.original_backup is not None:
                    detail, path, inputs = self.original_backup.verify(safety, state, current, belief)
                    self._remainder_status.update(checked=True, check=detail)
                    if detail['valid']:
                        self._remainder_used = True
                        self._remainder_status.update(used=True, remaining_window_valid=True,
                            next_control=inputs[1].tolist())
                        result = dict(control=inputs[1].copy(), controls=inputs[1:].copy(),
                            path=path[1:].copy(),
                            scope='original_backup_remaining_absolute_window',
                            finite=False, immediate_valid=True,
                            static=detail['static'], full=detail['full'], immediate=detail['immediate'],
                            remaining_window_valid=True, fresh_full_horizon=False)
                result['compute_ms'] = 1000*(perf_counter()-began)
                return result

            def checked(safety, path, controls, belief):
                detail = old_checked(safety, path, controls, belief)
                if self._remainder_used and not detail['finite']:
                    # Before detection, an information-only prefix must not
                    # discard this verified dynamic remainder. Fresh full
                    # planner rollouts retain their original acceptance rule.
                    detail.update(immediate_valid=False, prefix_blocked_by_valid_remainder=True)
                return detail

            clock.feedback, clock.checked = feedback, checked
            try:
                yield
            finally:
                clock.feedback, clock.checked = old_feedback, old_checked

    def decide(self, observation):
        began = perf_counter()
        state, reviewed = self.ego.copy(), self.pending
        control, timing = super().decide(observation)
        status = self._remainder_status
        status['scheduled'] = bool(self._remainder_used and
            timing['continuation_scope'] == 'original_backup_remaining_absolute_window' and
            not timing['executor_deadline_miss'])
        if timing['selected_finite']:
            source = reviewed if timing['planner_accepted'] else self._fresh_feedback
            plan = FinitePlan(self.tick,
                np.concatenate([state[None], np.asarray(source['path'])]).copy(),
                np.concatenate([self.current[None], np.asarray(source['controls'])]).copy(),
                'actually_selected_original_full', timing['continuation_scope'], '')
            assert len(plan.path) == len(plan.controls)+1
            self.original_backup = plan
            status.update(new_original_plan_tick=plan.tick, new_original_plan_end_tick=plan.end_tick)
        timing['original_backup_remainder'] = status
        # Keep the historical full-horizon failure metric unchanged in meaning.
        # A valid absolute remainder has its own separate field and expiry.
        timing['remaining_window_valid'] = bool(status['scheduled'])
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control, timing
