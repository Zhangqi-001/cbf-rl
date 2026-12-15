"""Isolated native transfer repair for retained nominal contract remainders.

Rebase only within the declared one-step physical model-error envelope, retain
the original full nominal verifier, and add a native two-command check. This is
an empirical feedback adaptation, not a new invariance certificate.
"""

from functools import wraps

import numpy as np
from collections import Counter

from src.stage3e.execution import prediction
from .metadrive_physical_bridge import com_prediction


COUNTS = Counter()


def install():
    from .path_braking_recourse import PrefixPlan
    from .conditional_return import ConditionalReturnPlan
    from .plan_retention import FinitePlan
    from . import metadrive_contract_task as task_module

    for cls in (FinitePlan, PrefixPlan, ConditionalReturnPlan):
        original = cls.verify
        if getattr(original, "_native_feedback_rebase", False):
            continue

        def make_verify(function):
            @wraps(function)
            def verify(plan, safety, state, current, belief):
                task = task_module.ACTIVE
                if (task is None or not task.queue_recheck
                        or belief is not task.controller.belief):
                    return function(plan, safety, state, current, belief)
                COUNTS["current_native_verification_calls"] += 1
                index = int(belief.tick) - plan.tick
                if index < 0 or index + 1 >= len(plan.controls):
                    return function(plan, safety, state, current, belief)
                error = np.asarray(state) - plan.path[index]
                error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
                current_error = float(np.max(abs(
                    np.asarray(current) - plan.controls[index])))
                changed = bool(abs(error).max() > safety.cfg["stage3e_state_tolerance"])
                if (not changed or current_error > 1e-8
                        or np.any(abs(error) > task.empirical_error_bound)):
                    COUNTS["original_verifier_retained"] += 1
                    return function(plan, safety, state, current, belief)
                COUNTS["state_rebase_attempts"] += 1
                old_path = plan.path.copy()
                plan.path[index:] = prediction(state, plan.controls[index:], safety.cfg)
                plan.__dict__.pop("_received_queue_cache", None)
                result = function(plan, safety, state, current, belief)
                detail, path, inputs = result
                native_passed, native_margin = False, None
                if detail.get("valid") and inputs is not None:
                    native = [np.asarray(state).copy()]
                    for u in inputs[:2]:
                        native.append(com_prediction(
                            native[-1], u, safety.cfg["dt"], safety.cfg["vmax"],
                            float(task.native_env.agent.REAR_WHEELBASE) / task.bridge.scale))
                    margins = safety.adjusted(np.asarray(native)[:, None], belief.tick)[:, 0]
                    inflation = (np.linalg.norm(task.empirical_error_bound[:2])
                        + safety.radius * task.empirical_error_bound[2]
                        + task.empirical_error_bound[3] * safety.cfg["dt"])
                    native_margin = float(margins.min() - 2 * inflation)
                    native_passed = native_margin >= 0.
                if not native_passed:
                    COUNTS["native_or_original_check_rejected"] += 1
                    plan.path = old_path
                    plan.__dict__.pop("_received_queue_cache", None)
                    detail = dict(detail, valid=False,
                                  reason="native_rebased_window_unavailable")
                else:
                    COUNTS["native_rebase_checks_passed"] += 1
                detail = dict(detail, native_feedback_rebase=changed,
                    nominal_full_verifier_preserved=True,
                    original_path_state_error=error.tolist(),
                    native_two_command_margin=native_margin,
                    native_two_command_passed=bool(native_passed),
                    native_error_bound=task.empirical_error_bound.tolist(),
                    persistent_certified=False)
                return detail, path if native_passed else None, inputs if native_passed else None

            verify._native_feedback_rebase = True
            return verify

        cls.verify = make_verify(original)
