"""Reauthor arrived complete references against a new actual control queue."""

from copy import copy
from functools import wraps
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .conditional_return import ConditionalReturnPlan
from .observed_goal_program import ObservedGoalProgram, propose
from .path_braking_recourse import PrefixPlan
from .reference_handoff_contract import CompleteHandoffGoalProgram
from .scalar_prediction import prediction as scalar_prediction
from src.stage3e.execution import propagated


def reauthor_seed(env, original, age, window, budget_ms=28.):
    """Use turning inputs as a seed, integrate anew, and repair both goal tails."""
    from types import MethodType
    from .fast_heading_guide import query as fast_heading_query
    from .nonholonomic_task_path import plan as static_plan

    began = perf_counter()
    detail = dict(found=False, old_controls_are_geometry_seed_only=True)
    if len(original.controls) < age + window + 1:
        return None, dict(detail, reason="insufficient_seed_controls")
    controls = original.controls[age:age + window + 1].copy()
    controls[0] = env.current
    rates = np.asarray([env.cfg["a_rate"], env.cfg["k_rate"]]) * env.cfg["dt"]
    lower = np.asarray([env.cfg["amin"], -env.cfg["kmax"]])
    upper = np.asarray([env.cfg["amax"], env.cfg["kmax"]])
    for index in range(1, len(controls)):
        controls[index] = np.clip(
            controls[index],
            np.maximum(lower, controls[index - 1] - rates),
            np.minimum(upper, controls[index - 1] + rates))
    exact = scalar_prediction(env.ego, controls, env.cfg)
    seed = PrefixPlan(env.tick, exact, controls, "reauthored_complete_seed", "arrived")
    env.safety.prepare(env.belief, env.map)
    checked, _, _ = seed.verify(env.safety, env.ego, env.current, env.belief)
    detail["current_seed_check"] = checked
    if not checked["valid"]:
        return None, dict(detail, reason="fresh_seed_window_rejected")
    guide = copy(env.online_guide)
    guide.query = MethodType(fast_heading_query, guide)
    routes = []
    for speed in [1.2, 1.6]:
        remaining = budget_ms / 1000 - (perf_counter() - began)
        if remaining < .002:
            return None, dict(detail, reason="reauthor_budget_exhausted", routes=routes)
        path, inputs, info = static_plan(
            env.map, exact[window], env.goal, env.cfg, guide,
            settings=dict(
                speed=speed, primitive_ticks=8, maximum_nodes=8000,
                time_limit_s=min(.012, remaining)),
            initial_control=controls[window], reintegrator=scalar_prediction)
        routes.append(info)
        if path is None or window + len(inputs) > env.cfg["max_steps"] - env.tick:
            return None, dict(detail, reason="no_complete_current_goal_tail", routes=routes)
        if speed == 1.2:
            reserve_steps = window + len(inputs)
        else:
            goal_controls = np.r_[controls[:window], inputs]
            goal_path = np.r_[exact[:window], path]
    detail.update(
        found=True, reason="current_seed_and_two_complete_tails",
        goal_step=len(goal_controls), parameters=[1.6, 1.2],
        lower_speed_reserve_available=True,
        lower_speed_reserve_parameters=[1.2, 1.2],
        lower_speed_reserve_goal_step=reserve_steps,
        task_time_reserve_intervals=env.cfg["max_steps"] - env.tick - reserve_steps,
        static_margin=min(
            float(env.safety.static_margin(goal_path[:, :2]).min()),
            routes[-1]["static_margin"]),
        reserve_is_static_task_witness=True,
        reserve_is_dynamic_certificate=False, routes=routes,
        compute_ms=(perf_counter() - began) * 1000)
    if detail["compute_ms"] > budget_ms:
        return None, dict(detail, found=False, reason="reauthor_budget_exceeded")
    plan = CompleteHandoffGoalProgram(
        env.tick, goal_path, goal_controls, goal_path, detail, window)
    return plan, detail


def renew(env, old):
    """Return a fresh checked contract, never an old executable trajectory."""
    began = perf_counter()
    diagnostic = dict(found=False, current_tick=env.tick,
                      prior_source_tick=old["source_tick"])
    env._deadline_complete_reauth_detail = diagnostic
    original = old.get("plan")
    age = env.tick - old["source_tick"]
    if (not isinstance(original, ObservedGoalProgram)
            or not env.belief.detected_ever or not 1 <= age <= 10
            or env.tick * env.cfg["dt"] + env.observe_ms / 1000
            < old["causal_ready_s"]):
        diagnostic["reason"] = "not_a_ready_detected_complete_reference"
        return None
    reference = getattr(original, "continuation_reference",
                        getattr(original, "reference", None))
    if reference is None:
        diagnostic["reason"] = "no_complete_reference"
        return None
    # The default for the next boundary is optional; the current interval's
    # input has already been consumed from the authoritative execution queue.
    view = SimpleNamespace(
        cfg=env.cfg, ego=np.asarray(env.ego).copy(),
        current=np.asarray(env.current).copy(),
        safety=env.safety, map=env.map, belief=env.belief,
        tick=env.tick, scheduled=None)
    window = int(getattr(original, "window", 25))
    old_window = ObservedGoalProgram.window
    try:
        ObservedGoalProgram.window = window
        fresh, detail = propose(
            view, reference, verify_output=False,
            speed_reserve=True, moving_renewal=True)
    finally:
        ObservedGoalProgram.window = old_window
    diagnostic["tracking_reauthor"] = detail
    if fresh is None or not detail.get("lower_speed_reserve_available", False):
        fresh, detail = reauthor_seed(env, original, age, window)
        diagnostic["seed_reauthor"] = detail
        if fresh is None:
            diagnostic["reason"] = "no_current_complete_tracking_or_seed_program"
            return None
        reference = fresh.reference
    witness = dict(
        detail, complete_static_goal_program=True,
        previous_source_tick=old["source_tick"], source_tick=env.tick,
        late_complete_reference_reauthored=True,
        old_trajectory_executed=False, fresh_current_queue=True)
    program = CompleteHandoffGoalProgram(
        env.tick, fresh.path, fresh.controls, reference, witness, window)
    env.safety.prepare(env.belief, env.map)
    checked, _, _ = ConditionalReturnPlan.verify(
        program, env.safety, env.ego, env.current, env.belief)
    future = propagated(env.belief, env.tick + 1)
    future_safety = copy(env.safety)
    future_safety.trees, future_safety.occupancy = {}, None
    future_safety.prepare(future, env.map)
    successor, _, _ = ConditionalReturnPlan.verify(
        program, future_safety, program.path[1], program.controls[1], future)
    diagnostic.update(current_check=checked, next_check=successor)
    if not checked["valid"] or not successor["valid"]:
        diagnostic["reason"] = "current_or_next_window_rejected"
        return None
    witness.update(
        one_step_renewal_reserve_available=True,
        successor_support_propagated_without_future_observations=True,
        one_step_renewal_full_margin=successor["full"])
    program.completion_witness = dict(witness)
    elapsed = (perf_counter() - began) * 1000
    diagnostic.update(found=True, reason="fresh_complete_contract", compute_ms=elapsed)
    result = dict(
        old, plan=program, choice=1, option=-6000,
        previous_source_bank_ms=old.get("bank_ms"),
        previous_source_worker_ms=old.get("worker_ms"),
        bank_ms=0., worker_ms=0., current_parent_reauthor_ms=elapsed,
        source_tick=env.tick, state=np.asarray(env.ego).copy(),
        current=np.asarray(env.current).copy(),
        support=env.belief.active.copy(), advice_kind="observed_goal_program",
        bank=dict(goal_program=witness, late_complete_reauthor_ms=elapsed,
                  current_and_next_received_support_checks=True),
        selection=dict(
            selected=1, choice_rule="fresh_checked_complete_reference",
            late_complete_reference_reauthored=True,
            prior_source_tick=old["source_tick"], reauthored_at_tick=env.tick,
            prior_result_ready_s=old["causal_ready_s"],
            current_and_next_window_checked=True,
            old_trajectory_executed=False, old_neural_scores_reused=False,
            current_reauthor_ms=elapsed,
            original_cutoff_and_dispatch_deadline_retained=True,
            hidden_truth_used=False))
    # All learned features and probabilities belonged to the previous source.
    for key in ("training_input", "geometric_training_input", "features",
                "candidate_plans", "candidate_indices"):
        result.pop(key, None)
    return result


def install():
    from . import late_return_revalidation as module
    from . import parallel_contract_adviser as advisory
    from . import post_default_adviser as post
    from .joint_observed_reserve import JointObservedReserveEnv
    from .progress_watchdog_env import ProgressWatchdogJointObservedReserveEnv

    original = module.renew
    original_init = advisory.Adviser.__init__
    original_finish = post.finish_ready_advice
    original_opportunity = ProgressWatchdogJointObservedReserveEnv.early_opportunity
    original_handoff = JointObservedReserveEnv.finish_goal_program_handoff
    original_verify = ObservedGoalProgram.verify
    original_received = ObservedGoalProgram.verify_received

    @wraps(original_verify)
    def verify(plan, safety, state, current, belief):
        window = int(plan.window)
        if getattr(plan, "_deadline_verified_window", None) != window:
            plan.__dict__.pop("_received_queue_cache", None)
        previous_window = ObservedGoalProgram.window
        try:
            # Renewal must generate at the same window it will actually
            # execute. Annotating a cached short check as long is invalid.
            ObservedGoalProgram.window = window
            result = original_verify(plan, safety, state, current, belief)
        finally:
            ObservedGoalProgram.window = previous_window
        plan._deadline_verified_window = window
        return result

    @wraps(original_received)
    def received(plan, safety, state, current, belief):
        checked_until = getattr(plan, "_deadline_complete_checked_until", None)
        # Do not mutate a still-certified program during a failed renewal.
        # The legacy renewal can replace its controls before discovering that
        # the longer requested window does not pass.
        detail, path, inputs = ConditionalReturnPlan.verify(
            plan, safety, state, current, belief)
        if (not detail["valid"] and
                (checked_until is None or checked_until <= belief.tick + 1)):
            detail, path, inputs = original_received(
                plan, safety, state, current, belief)
        full_detail = dict(detail)
        if detail["valid"] and len(inputs) > 1:
            future = propagated(belief, belief.tick + 1)
            future_safety = copy(safety)
            future_safety.trees, future_safety.occupancy = {}, None
            future_safety.prepare(future, safety.map)
            successor, _, _ = ConditionalReturnPlan.verify(
                plan, future_safety, path[1], inputs[1], future)
            detail = dict(
                detail, complete_contract_window_consistent=True,
                next_propagated_window_check=successor,
                no_future_observation_assumed=True)
            if not successor["valid"]:
                detail.update(
                    valid=False, reason="next_propagated_complete_window_rejected",
                    current_window_valid=True)
        if detail["valid"]:
            plan._deadline_complete_checked_until = min(
                plan.end_tick, belief.tick + int(plan.window) + 1)
            plan._deadline_complete_renewal_needed_tick = None
            detail.update(
                finite_scope="received_complete_current_and_next_window",
                absolute_complete_check_until=plan._deadline_complete_checked_until,
                static_goal_program=True, static_goal_reference_available=True,
                positive_detection_received=bool(belief.detected_ever),
                dynamic_certificate=False, persistent_certified=False)
            return detail, path, inputs
        remaining = (0 if checked_until is None else
                     int(checked_until - belief.tick))
        if remaining >= 2:
            requested = int(plan.window)
            try:
                plan.window = remaining - 1
                remainder, kept_path, kept_inputs = ConditionalReturnPlan.verify(
                    plan, safety, state, current, belief)
            finally:
                plan.window = requested
            if remainder["valid"]:
                plan._deadline_complete_renewal_needed_tick = belief.tick
                remainder.update(
                    finite_scope="received_checked_complete_absolute_remainder",
                    absolute_complete_check_until=checked_until,
                    checked_remaining_intervals=remaining,
                    requested_renewal_window=requested,
                    full_renewal_rejection=detail,
                    previous_full_window_check=full_detail,
                    absolute_check_expiry_not_extended=True,
                    complete_async_renewal_requested=True,
                    static_goal_program=True, static_goal_reference_available=True,
                    current_observation_only=True,
                    positive_detection_received=bool(belief.detected_ever),
                    dynamic_certificate=False, persistent_certified=False)
                return remainder, kept_path, kept_inputs
        plan._deadline_complete_renewal_needed_tick = belief.tick
        return detail, path, inputs

    @wraps(original_handoff)
    def handoff(env, active, timing):
        original_handoff(env, active, timing)
        kept_remainder = bool(
            isinstance(env.prefix_plan, ObservedGoalProgram)
            and getattr(env.prefix_plan,
                        "_deadline_complete_renewal_needed_tick", None) is not None)
        if active and (not isinstance(env.prefix_plan, ObservedGoalProgram)
                       or kept_remainder):
            previous = env.contract_until
            env.contract_until = min(previous, env.tick + 1) if previous is not None else env.tick + 1
            env.observed_prefix_done = False
            env.observed_adviser_next = env.tick + 1
            env.observed_attempts = env.adviser_attempts = 0
            env.goal_program_force_prefix_fallback = False
            env._deadline_complete_handoff_tick = env.tick
            timing["complete_contract_handoff"] = dict(
                rejected_complete_contract_expired=True,
                previous_contract_until=previous,
                new_contract_until=env.contract_until,
                checked_fallback_preserved=True,
                checked_complete_remainder_preserved=kept_remainder,
                full_complete_query_next_cycle=True,
                scheduled_input_and_issued_packet_unchanged=True)

    @wraps(original_init)
    def initialize(adviser, env, *args, **kwargs):
        original_init(adviser, env, *args, **kwargs)
        if getattr(env, "adviser_candidate_kind", "") in (
                "observed_goal_program", "observed_goal_or_prefix"):
            adviser.revalidate_unchanged = True
            adviser.deadline_complete_reauthor = True

    @wraps(original_opportunity)
    def opportunity(env):
        exited = getattr(env, "_deadline_complete_handoff_tick", None)
        if exited is not None:
            if env.tick > exited + 10:
                env._deadline_complete_handoff_tick = None
            elif (env.tick > exited and env.belief.detected_ever
                  and (not isinstance(env.prefix_plan, ObservedGoalProgram)
                       or getattr(env.prefix_plan,
                                  "_deadline_complete_renewal_needed_tick", None)
                       is not None)):
                env.goal_program_force_prefix_fallback = False
                return True
        source_tick = getattr(env, "_deadline_complete_late_tick", None)
        if source_tick is not None:
            age = env.tick - source_tick
            if age > 10:
                env._deadline_complete_late_tick = None
            elif age >= 1 and env.belief.detected_ever:
                adviser = getattr(env, "observed_adviser", None)
                if adviser is not None:
                    ready = (adviser.late_return_cache is not None or
                             (adviser.outstanding and adviser.connection.poll()))
                    if ready:
                        # The original post-default contract gate still
                        # prevents replacing an unfinished committed contract.
                        return True
        return original_opportunity(env)

    @wraps(original_finish)
    def finish(env, context, admitted, clock_ms):
        detail = env.adviser_detail
        source_tick = getattr(env, "_deadline_complete_late_tick", None)
        if (env.belief.detected_ever and detail.get("attempted")
                and getattr(env.adviser, "deadline_complete_reauthor", False)):
            if detail.get("reason") == "post_default_adviser_cutoff":
                env._deadline_complete_late_tick = env.tick
                env.observed_adviser_next = env.tick + 1
            elif (detail.get("late_unchanged_queue_revalidation") or
                  detail.get("late_return_reconstruction")):
                env._deadline_complete_late_tick = None
            detail["deadline_complete_next_cycle_reauthor"] = dict(
                pending_source_tick=getattr(env, "_deadline_complete_late_tick", None),
                previous_pending_source_tick=source_tick,
                old_result_never_applied_directly=True,
                received_result_required=True,
                bounded_age_intervals=10)
            diagnostic = getattr(env, "_deadline_complete_reauth_detail", None)
            if diagnostic is not None:
                detail["complete_reauthor_diagnostic"] = diagnostic
        if admitted and isinstance(env.prefix_plan, ObservedGoalProgram):
            env._deadline_complete_handoff_tick = None
        return original_finish(env, context, admitted, clock_ms)

    @wraps(original)
    def received_complete(env, old):
        if (env.belief.detected_ever
                and isinstance(old.get("plan"), ObservedGoalProgram)):
            return renew(env, old)
        return original(env, old)

    module.renew = received_complete
    advisory.Adviser.__init__ = initialize
    ObservedGoalProgram.verify = verify
    ObservedGoalProgram.verify_received = received
    JointObservedReserveEnv.finish_goal_program_handoff = handoff
    ProgressWatchdogJointObservedReserveEnv.early_opportunity = opportunity
    post.finish_ready_advice = finish
