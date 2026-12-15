"""Fresh admission of delayed planner packets after bounded native model error.

Only the physical-state anchor is rebuilt. Command sequences, observation
support, ready times, deadlines and the original full verifier are retained.
An additional two-command native check is empirical, not an invariant.
"""

from collections import Counter
from functools import wraps
from time import perf_counter

import numpy as np

from src.stage3e.execution import prediction
from src.unstructured_v1.geometry import wrap


COUNTS = Counter()


def recheck(task, env):
    from .metadrive_physical_bridge import com_prediction

    packet, cfg = env.pending, env.cfg
    detail = dict(attempted=False, reanchored=False,
                  hidden_truth_used=False, persistent_certified=False)
    if packet is None or packet["apply_tick"] != env.tick + 1:
        detail["reason"] = "no_packet_at_next_application"
        return detail
    # ExecutionEnv applies this already admitted command before considering
    # the pending packet. Do not repair a different command or a missed tick.
    current = env.current.copy()
    if env.scheduled is not None:
        error = env.ego - env.scheduled["predicted_state"]
        error[2] = wrap(error[2])
        if abs(error).max() <= cfg["stage3e_state_tolerance"]:
            current = np.asarray(env.scheduled["control"]).copy()
    if np.max(abs(current - packet["predicted_previous"])) > 1e-8:
        detail["reason"] = "committed_command_changed"
        return detail
    lead = prediction(env.ego, [current], cfg)[-1]
    error = lead - packet["predicted_state"]
    error[2] = wrap(error[2])
    detail["original_switch_state_error"] = error.tolist()
    if abs(error).max() <= cfg["stage3e_state_tolerance"]:
        detail["reason"] = "original_state_match"
        return detail
    if np.any(abs(error) > task.empirical_error_bound):
        detail["reason"] = "outside_empirical_native_envelope"
        COUNTS["outside_empirical_native_envelope"] += 1
        return detail
    detail["attempted"] = True
    COUNTS["bounded_packet_recheck_attempts"] += 1
    controls = np.asarray(packet["controls"])
    if (len(controls) == 0
            or np.max(abs(controls[0] - packet["control"])) > 1e-8):
        detail["reason"] = "packet_command_inconsistent"
        return detail
    limits = np.asarray([cfg["a_rate"], cfg["k_rate"]]) * cfg["dt"]
    changes = np.diff(np.vstack([current, controls]), axis=0)
    rate_ok = bool(np.all(abs(changes) <= limits + 1e-8))
    bounds_ok = bool(np.all((controls[:, 0] >= cfg["amin"])
                           & (controls[:, 0] <= cfg["amax"])
                           & (abs(controls[:, 1]) <= cfg["kmax"])))
    path = prediction(lead, controls, cfg)
    safety = env.safety
    safety.prepare(env.belief, env.map)
    rear = float(task.native_env.agent.REAR_WHEELBASE) / task.bridge.scale
    native = [env.ego.copy()]
    for command in [current, controls[0]]:
        native.append(com_prediction(native[-1], command, cfg["dt"],
                                     cfg["vmax"], rear))
    native_margins = safety.adjusted(
        np.asarray(native)[:, None], env.belief.tick)[:, 0]
    one_step_inflation = (
        float(np.linalg.norm(task.empirical_error_bound[:2]))
        + safety.radius * task.empirical_error_bound[2]
        + task.empirical_error_bound[3] * cfg["dt"])
    # The second interval includes both one-step error enclosures. This is a
    # conservative local diagnostic, not a long-horizon native error bound.
    lower = float((native_margins.min(axis=1)
                   - np.arange(3) * one_step_inflation).min())
    passed = bool(rate_ok and bounds_ok and lower >= 0.)
    detail.update(rate_ok=rate_ok, bounds_ok=bounds_ok,
                  native_two_interval_margin=lower,
                  empirical_error_bound=task.empirical_error_bound.tolist(),
                  original_support_and_deadlines_retained=True,
                  original_full_verifier_still_required=True)
    if passed:
        packet["predicted_state"] = lead
        packet["path"] = path
        detail.update(reanchored=True, reason="fresh_native_window_passed")
        COUNTS["fresh_native_windows_passed"] += 1
    else:
        detail["reason"] = "fresh_native_window_rejected"
        COUNTS["fresh_native_windows_rejected"] += 1
    return detail


def install():
    from src.stage3e.env import ExecutionEnv
    from . import metadrive_contract_task as tasks

    original = ExecutionEnv.decide
    if getattr(original, "_native_pending_recheck", False):
        return

    @wraps(original)
    def decide(env, obs):
        task = tasks.ACTIVE
        if task is None or task.controller is not env or not task.queue_recheck:
            return original(env, obs)
        began = perf_counter()
        detail = recheck(task, env)
        elapsed = 1000 * (perf_counter() - began)
        observation_ms = env.observe_ms
        env.observe_ms += elapsed
        try:
            command, timing = original(env, obs)
        finally:
            env.observe_ms = observation_ms
        detail["measured_extra_ms"] = elapsed
        detail["planner_accepted_after_original_checks"] = bool(
            timing["planner_accepted"])
        timing["native_pending_recheck"] = detail
        COUNTS["planner_packets_accepted"] += int(timing["planner_accepted"])
        return command, timing

    decide._native_pending_recheck = True
    ExecutionEnv.decide = decide
