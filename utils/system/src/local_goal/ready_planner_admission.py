"""Admit a ready verified planner before computing an unused backup library.

The original executor still performs its complete admission check and actual
deadline accounting. Retained control contracts keep their existing priority.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .admitted_contract import AdmittedAnticipatoryEnv
from .fresh_current_contract import FreshCurrentContractEnv
from .rolling_static_env import StaticRollingEnv
from src.stage3e.execution import prediction, propagated


class ReadyPlannerMixin:
    ready_planner_enabled = True

    @contextmanager
    def mobile_hooks(self):
        import src.stage3e.env as executor
        with super().mobile_hooks():
            original = executor.feedback
            self.ready_planner_detail = dict(checked=False, backup_generation_skipped=False,
                                             retained_contract_priority=True)
            def feedback(safety, state, current, belief):
                began = perf_counter()
                result = self.pending
                cfg = self.cfg
                active_prefix = self.prefix_plan is not None and self.tick < self.prefix_until
                other_commitment = any(getattr(self, name, None) is not None
                                       for name in ['committed_flow', 'mobile_plan', 'viability_plan'])
                if result is None or active_prefix or other_commitment:
                    return original(safety, state, current, belief)
                now = self.tick * cfg['dt']
                deadline = now + cfg['dt'] - cfg['sub_dt']
                if result['apply_tick'] != self.tick + 1 or result['ready_s'] > deadline:
                    return original(safety, state, current, belief)
                expected = prediction(state, [current], cfg)[-1]
                error = expected - result['predicted_state']
                error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
                compatible = bool(abs(error).max() <= cfg['stage3e_state_tolerance'] and
                                  abs(current - result['predicted_previous']).max() < 1e-8)
                if not compatible:
                    return original(safety, state, current, belief)
                future = propagated(belief, self.tick + 1)
                support_subset = not len(np.setdiff1d(future.active, result['predicted_active']))
                rate_ok = bool(np.all(abs(result['control'] - current) <=
                                     np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt'] + 1e-8))
                if not support_subset or not rate_ok:
                    return original(safety, state, current, belief)
                whole = np.concatenate([np.asarray(state)[None], result['path']])
                check = executor.checked(safety, whole, result['controls'], belief)
                # Use only the original full-path admission scope. A short
                # information maneuver still goes through the regular backup.
                if not check['finite']:
                    return original(safety, state, current, belief)
                self.ready_planner_detail.update(checked=True, backup_generation_skipped=True,
                    check_ms=1000 * (perf_counter() - began), full_margin=check['full'],
                    support_subset=True, queue_compatible=True, input_rate_valid=True,
                    deadline_relaxed=False, original_final_admission_retained=True)
                return dict(control=result['control'].copy(), path=result['path'].copy(),
                    controls=result['controls'].copy(), scope='verified_ready_planner', **check,
                    compute_ms=1000 * (perf_counter() - began))
            executor.feedback = feedback
            try:
                yield
            finally:
                executor.feedback = original

    def decide(self, observation):
        control, timing = super().decide(observation)
        detail = self.ready_planner_detail
        if detail['backup_generation_skipped']:
            assert (timing['planner_accepted'] or timing['executor_deadline_miss'] or
                    (detail.get('replaced_by_verified_adviser', False) and self.prefix_active
                     and timing['continuation_scope'] == 'online_checked_moving_prefix'))
        timing['ready_planner_admission'] = detail
        return control, timing


class ReadyAnticipatoryEnv(ReadyPlannerMixin, AdmittedAnticipatoryEnv):
    pass


class ReadyFreshEnv(ReadyPlannerMixin, FreshCurrentContractEnv):
    pass


class ReadyRollingEnv(ReadyPlannerMixin, StaticRollingEnv):
    pass


from .observed_contract_dispatch import ObservedDispatchEnv


class ReadyObservedDispatchEnv(ReadyPlannerMixin, ObservedDispatchEnv):
    pass
