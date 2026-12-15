"""Avoid an indefinite input hold when the original best-effort input improves
the same empirical clearance bounds.

This diagnostic acts only on already-uncertified best-effort packets. It never
turns a negative margin into a certificate or changes a certified admission.
"""

from collections import Counter
from time import perf_counter

import numpy as np

from .metadrive_physical_bridge import com_prediction
from src.unstructured_v1.geometry import wrap


COUNTS = Counter()


def install():
    from .metadrive_contract_task import NativeContractTask

    original = NativeContractTask.revalidate_scheduled
    if getattr(original, "_uncertified_handoff", False):
        return

    def revalidate(task):
        began = perf_counter()
        detail = original(task)
        env, cfg = task.controller, task.controller.cfg
        packet = env.scheduled
        if (packet is None or detail.get("reanchored")
                or detail.get("reason") != "fresh_native_check_failed"
                or packet.get("apply_tick") != env.tick
                or packet.get("scope") != "best_effort_no_valid_backup"):
            return detail
        error = env.ego - packet["predicted_state"]
        error[2] = wrap(error[2])
        if np.any(abs(error) > task.empirical_error_bound):
            return detail
        desired, held = np.asarray(packet["control"]), env.current.copy()
        limits = np.array([cfg["a_rate"], cfg["k_rate"]]) * cfg["dt"]
        if (np.any(abs(desired - held) > limits + 1e-8)
                or not cfg["amin"] <= desired[0] <= cfg["amax"]
                or abs(desired[1]) > cfg["kmax"]
                or np.max(abs(desired - held)) <= 1e-8):
            return detail
        COUNTS["uncertified_comparisons"] += 1
        rear = float(task.native_env.agent.REAR_WHEELBASE) / task.bridge.scale
        held_end = com_prediction(env.ego, held, cfg["dt"], cfg["vmax"], rear)
        desired_end = com_prediction(env.ego, desired, cfg["dt"], cfg["vmax"], rear)
        # Axis 1 is the alternative, not elapsed time. Both alternatives use
        # exactly the same current occupancy and one-interval prediction time.
        paths = np.stack([
            np.stack([env.ego, env.ego]),
            np.stack([held_end, desired_end])])
        env.safety.prepare(env.belief, env.map)
        margins = env.safety.adjusted(paths, env.belief.tick)
        inflation = (np.linalg.norm(task.empirical_error_bound[:2])
                     + env.safety.radius * task.empirical_error_bound[2]
                     + task.empirical_error_bound[3] * cfg["dt"] / 2.)
        held_lower = margins[1, 0] - inflation
        desired_lower = margins[1, 1] - inflation
        dominates = bool(
            np.all(desired_lower >= held_lower - 1e-9)
            and desired_lower.min() > held_lower.min() + 1e-5)
        detail["uncertified_handoff"] = dict(
            compared=True, dominant=dominates,
            held_endpoint_lower=held_lower.tolist(),
            desired_endpoint_lower=desired_lower.tolist(),
            original_scope=packet["scope"], certified=False,
            measured_total_check_ms=1000 * (perf_counter() - began),
            hidden_truth_used=False)
        if dominates:
            # The original controller selected an uncertified risk-minimizing
            # input. Preserve that label; only rebuild its physical anchor.
            packet["predicted_state"] = env.ego.copy()
            detail.update(reanchored=True,
                          reason="uncertified_best_effort_clearance_dominance",
                          positive_margin_certificate=False)
            COUNTS["uncertified_dominating_inputs_readmitted"] += 1
        return detail

    revalidate._uncertified_handoff = True
    NativeContractTask.revalidate_scheduled = revalidate
