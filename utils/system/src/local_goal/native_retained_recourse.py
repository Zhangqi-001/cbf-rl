"""Recheck the same short native recourse before rebuilding its candidate bank.

Only plain observation-prefix plans are retained. The absolute expiry and
remaining controls do not change; nominal full-window and native two-command
checks must both pass from current measured state and lawful occupancy.
"""

from collections import Counter
from contextlib import contextmanager
from functools import wraps
from time import perf_counter

import numpy as np

from src.stage3e.execution import prediction
from src.unstructured_v1.geometry import wrap
from .metadrive_physical_bridge import com_prediction
from .path_braking_recourse import PrefixPlan


COUNTS = Counter()


def retained(task, view):
    env = task.controller
    source = getattr(env, "prefix_plan", None)
    if type(source) is not PrefixPlan or view.tick >= env.prefix_until:
        return None, "no_plain_unexpired_prefix"
    age = view.tick - getattr(env, "_native_last_full_recourse_tick", -100)
    if not 0 < age < 5:
        return None, "renewal_boundary"
    index = view.tick - source.tick
    if index < 0 or index + 2 >= len(source.controls):
        return None, "insufficient_remaining_commands"
    error = np.asarray(view.ego) - source.path[index]
    error[2] = wrap(error[2])
    if np.any(abs(error) > task.empirical_error_bound):
        return None, "outside_native_error_envelope"
    inputs = source.controls[index:].copy()
    if np.max(abs(view.current - inputs[0])) > 1e-8:
        return None, "committed_input_changed"
    path = prediction(view.ego, inputs, view.cfg)
    candidate = PrefixPlan(view.tick, path, inputs, source.source, source.first)
    candidate._native_execution_until = int(env.prefix_until)
    assert candidate.end_tick == source.end_tick
    check, _, _ = candidate.verify(
        view.safety, view.ego, view.current, view.belief)
    if not check["valid"]:
        return None, "updated_full_window_rejected"
    rear = float(task.native_env.agent.REAR_WHEELBASE) / task.bridge.scale
    native = [np.asarray(view.ego).copy()]
    for command in inputs[:2]:
        native.append(com_prediction(native[-1], command, view.cfg["dt"],
                                     view.cfg["vmax"], rear))
    view.safety.prepare(view.belief, view.map)
    margins = view.safety.adjusted(np.asarray(native)[:, None], view.tick)[:, 0]
    inflation = (np.linalg.norm(task.empirical_error_bound[:2])
                 + view.safety.radius * task.empirical_error_bound[2]
                 + task.empirical_error_bound[3] * view.cfg["dt"])
    lower = float((margins.min(axis=1) - np.arange(3) * inflation).min())
    if lower < 0.:
        return None, "native_two_interval_rejected"
    return candidate, dict(
        found=True, source_plan_tick=source.tick, original_end_tick=source.end_tick,
        retained_until_tick=candidate.end_tick, remaining_intervals=len(inputs) - 1,
        original_execution_until_tick=int(env.prefix_until),
        age_since_full_search=age, unchanged_remaining_controls=True,
        original_state_error=error.tolist(), nominal_full_check=check,
        native_two_interval_margin=lower, hidden_truth_used=False,
        persistent_certified=False)


def wrap_proposer():
    from . import rolling_detected_recourse, metadrive_contract_task
    original = rolling_detected_recourse.propose
    if getattr(original, "_native_retained_recourse", False):
        return

    @wraps(original)
    def propose(view, reference):
        task = metadrive_contract_task.ACTIVE
        if task is None or view.belief is not task.controller.belief:
            return original(view, reference)
        began = perf_counter()
        candidate, detail = retained(task, view)
        COUNTS["retention_checks"] += 1
        if candidate is not None:
            COUNTS["full_window_native_retention_passed"] += 1
            return candidate, dict(
                candidates=0, valid_by_horizon={str(len(candidate.controls) - 1): 1},
                selected=dict(horizon=len(candidate.controls) - 1,
                              family="retained_received_recourse"),
                native_retained_recourse=detail,
                compute_ms=1000 * (perf_counter() - began),
                hidden_truth_used=False, persistent_certified=False,
                scope="Same absolute observation-prefix remainder, freshly rechecked.")
        COUNTS[str(detail)] += 1
        task.controller._native_last_full_recourse_tick = int(view.tick)
        return original(view, reference)

    propose._native_retained_recourse = True
    rolling_detected_recourse.propose = propose


def install():
    from .online_recourse import OnlineRecourseEnv
    from .moving_recourse import RecourseEnv
    from . import rolling_detected_recourse
    original = OnlineRecourseEnv.mobile_hooks

    @wraps(original)
    @contextmanager
    def mobile_hooks(env):
        # Outer rolling-goal/static/retention contexts replace the proposer at
        # entry. Install at the inner hook actually consulted by feedback.
        previous = rolling_detected_recourse.propose
        wrap_proposer()
        try:
            with original(env):
                yield
        finally:
            rolling_detected_recourse.propose = previous

    OnlineRecourseEnv.mobile_hooks = mobile_hooks
    original_set = RecourseEnv.set_prefix

    @wraps(original_set)
    def set_prefix(env, plan, intervals):
        until = getattr(plan, "_native_execution_until", None)
        if until is not None:
            intervals = min(intervals, max(0, until - env.tick))
        original_set(env, plan, intervals)
        if until is not None:
            assert env.prefix_until <= until

    RecourseEnv.set_prefix = set_prefix
