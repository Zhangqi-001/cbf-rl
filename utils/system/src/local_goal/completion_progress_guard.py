"""Distinguish a timed complete detour from distance-only stagnation."""

from functools import wraps

import numpy as np


def progress_contract(env):
    plan = getattr(env, "prefix_plan", None)
    if (not (getattr(plan, "is_reference_handoff_goal_program", False)
             or getattr(plan, "is_verified_completion_contract", False))
            or not getattr(env, "verified_goal_continuation", False)
            or not env.belief.detected_ever
            or env.tick >= env.prefix_until):
        return None
    index = int(env.tick - plan.tick)
    witness = getattr(plan, "completion_witness", {})
    goal_steps = int(witness.get("goal_step", len(plan.controls)))
    goal_tick = int(plan.tick + goal_steps)
    if (index < 0 or index >= len(plan.controls)
            or goal_tick > env.cfg["max_steps"] or env.tick >= goal_tick):
        return None
    error = np.asarray(env.ego) - plan.path[index]
    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
    current = np.asarray(env.current)
    queued = getattr(env, "scheduled", None)
    if queued is not None:
        queue_error = np.asarray(env.ego) - queued["predicted_state"]
        queue_error[2] = (queue_error[2] + np.pi) % (2 * np.pi) - np.pi
        if np.abs(queue_error).max() > env.cfg["stage3e_state_tolerance"]:
            return None
        # The boundary input has been dispatched but ExecutionEnv.decide has
        # not consumed it yet. Match the authoritative queue, as RecourseEnv
        # does before checking a prefix.
        current = np.asarray(queued["control"])
    control_error = float(np.abs(current - plan.controls[index]).max())
    state_error = float(np.abs(error).max())
    if (state_error > env.cfg["stage3e_state_tolerance"]
            or control_error > 1e-8):
        return None
    return dict(
        source_tick=int(env.tick), program_tick=int(plan.tick),
        remaining_program_intervals=goal_steps - index,
        declared_goal_tick=goal_tick,
        original_task_deadline=int(env.cfg["max_steps"]),
        state_error=state_error, committed_input_error=control_error,
        decision="defer_distance_only_stagnation_query",
        received_belief_recheck_still_required=True,
        risk_viability_watchdog_retained=True, hidden_truth_used=False,
        persistent_certified=False)


def install():
    from . import progress_watchdog_env

    original_trigger = progress_watchdog_env.progress_watchdog_trigger
    environment = progress_watchdog_env.ProgressWatchdogJointObservedReserveEnv
    original_decide = environment.decide

    @wraps(original_trigger)
    def trigger(env, *args, **kwargs):
        if kwargs.get("detected", False):
            contract = progress_contract(env)
            if contract is not None:
                env._complete_program_progress_guard = contract
                return None
        return original_trigger(env, *args, **kwargs)

    @wraps(original_decide)
    def decide(env, observation):
        env.__dict__.pop("_complete_program_progress_guard", None)
        control, timing = original_decide(env, observation)
        contract = getattr(env, "_complete_program_progress_guard", None)
        if contract is not None:
            timing["complete_program_progress_guard"] = contract
        return control, timing

    progress_watchdog_env.progress_watchdog_trigger = trigger
    environment.decide = decide
