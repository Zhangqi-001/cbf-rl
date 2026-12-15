"""Describe and reuse the actual undetected controller proposal once.

Reusing a proposal does not bypass its later independent queue, occupancy or
deadline check. Only a fully identical source queue may reuse the computation.
"""
from contextlib import contextmanager

import numpy as np

from . import fresh_current_contract, online_recourse
from .current_recourse_features import option_features
from .mobile_admission import lawful_view
from .proactive_contract import ProactiveReadyEnv, ProactiveObservedEnv


class ExecutionDefaultMixin:
    execution_default_enabled = True

    @contextmanager
    def actual_default_hooks(self):
        old_preview, old_track = fresh_current_contract.default_features, online_recourse.track
        self.actual_default_cache = None
        self.actual_default_detail = dict(prepared=False, reused=False, source_queue_matched=False,
                                         no_verifier_bypass=True, hidden_truth_used=False)

        def preview(env, fallback):
            if env is not self or env.belief.detected_ever or getattr(env, 's_continuation_wait', None) is not None:
                return old_preview(env, fallback)
            current = env.scheduled['control'] if env.scheduled is not None else env.current
            view = lawful_view(env, env.ego, current, env.belief)
            plan, detail = old_track(view, env.online_reference, env.online_mode, env.online_guide,
                native_rollout=env.online_native_rollout, budget_ms=env.online_budget_ms, repair_allowed=True)
            self.actual_default_cache = dict(tick=env.tick, state=env.ego.copy(), current=current.copy(),
                active=env.belief.active.copy(), reference=env.online_reference, guide=env.online_guide,
                mode=env.online_mode, native_rollout=env.online_native_rollout, budget_ms=env.online_budget_ms,
                plan=plan, detail=detail)
            self.actual_default_detail.update(prepared=True, preview_kind='actual_undetected_track',
                found=plan is not None, source_tick=env.tick,
                proposed_control=None if plan is None else plan.controls[1].tolist())
            descriptor = np.asarray(fallback, np.float32) if plan is None else option_features(env, plan.path, plan.controls)
            horizon = 0 if plan is None else len(plan.controls) - 1
            return np.r_[descriptor, horizon / 46., float(plan is not None)].astype(np.float32)

        def track(view, reference, mode, guide, native_rollout=False, budget_ms=None,
                  repair_allowed=True, repair_reference=None):
            saved = self.actual_default_cache
            same = (saved is not None and view.tick == saved['tick'] and reference is saved['reference']
                and guide is saved['guide'] and mode == saved['mode']
                and native_rollout == saved['native_rollout'] and budget_ms == saved['budget_ms']
                and repair_allowed and abs(view.ego - saved['state']).max() < 1e-8
                and abs(view.current - saved['current']).max() < 1e-8
                and np.array_equal(view.belief.active, saved['active']))
            if same:
                self.actual_default_detail.update(reused=True, source_queue_matched=True)
                return saved['plan'], dict(saved['detail'], actual_default_preview_reused=True)
            return old_track(view, reference, mode, guide, native_rollout=native_rollout,
                             budget_ms=budget_ms, repair_allowed=repair_allowed,
                             repair_reference=repair_reference)

        fresh_current_contract.default_features, online_recourse.track = preview, track
        try:
            yield
        finally:
            fresh_current_contract.default_features, online_recourse.track = old_preview, old_track

    def decide(self, observation):
        with self.actual_default_hooks():
            control, timing = super().decide(observation)
        timing['actual_default_contract'] = self.actual_default_detail
        return control, timing


class ExecutionDefaultProactiveEnv(ExecutionDefaultMixin, ProactiveReadyEnv):
    pass


class ExecutionDefaultObservedEnv(ExecutionDefaultMixin, ProactiveObservedEnv):
    pass
