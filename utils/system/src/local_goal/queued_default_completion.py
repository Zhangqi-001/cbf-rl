"""Complete an actual queued maneuver without changing its checked prefix."""

from copy import copy
from time import perf_counter
from types import MethodType

import numpy as np

from .conditional_return import ConditionalReturnPlan
from .fast_heading_guide import query as fast_heading_query
from .nonholonomic_task_path import plan as static_plan
from .reference_handoff_contract import CompleteHandoffGoalProgram
from .scalar_prediction import prediction
from src.stage3e.execution import propagated


def propose(public, prefix, budget_ms=22., minimum_window=None):
    began = perf_counter()
    detail = dict(
        found=False, actual_default_prefix_preserved=True,
        public_evidence_only=True, hidden_truth_used=False,
        dynamic_certificate=False, persistent_certified=False)
    assert not any(hasattr(public, name) for name in (
        "target", "hidden_exists", "truth_rng", "script"))
    current = (public.scheduled["control"] if public.scheduled is not None
               else public.current)
    horizon = len(prefix.controls) - 1
    if not public.belief.detected_ever or not 10 <= horizon <= 46:
        return None, dict(detail, reason="no_observed_full_default_prefix")
    if (prefix.tick != public.tick
            or not np.array_equal(prefix.controls[0], current)
            or not np.allclose(prefix.path[0], public.ego, atol=1e-8, rtol=0)):
        return None, dict(detail, reason="different_actual_state_or_input_queue")
    public.safety.prepare(public.belief, public.map)
    check, _, _ = prefix.verify(
        public.safety, public.ego, current, public.belief)
    if not check["valid"]:
        return None, dict(detail, reason="default_prefix_rejected", check=check)
    guide = copy(public.online_guide)
    guide.query = MethodType(fast_heading_query, guide)
    routes = []
    for speed in (1.2, 1.6):
        remaining = budget_ms / 1000 - (perf_counter() - began) - .003
        if remaining <= .001:
            return None, dict(detail, reason="completion_budget_exhausted", routes=routes)
        path, controls, route = static_plan(
            public.map, prefix.path[horizon], public.goal, public.cfg, guide,
            settings=dict(
                speed=speed, primitive_ticks=8, maximum_nodes=8000,
                time_limit_s=min(.012, remaining)),
            initial_control=prefix.controls[horizon], reintegrator=prediction)
        routes.append(route)
        if path is None:
            return None, dict(detail, reason="no_complete_default_goal_tail", routes=routes)
        if horizon + len(controls) > public.cfg["max_steps"] - public.tick:
            return None, dict(detail, reason="task_deadline_exceeded", routes=routes)
        if speed == 1.2:
            reserve_steps = horizon + len(controls)
        else:
            goal_path = np.r_[prefix.path[:horizon], path]
            goal_controls = np.r_[prefix.controls[:horizon], controls]
    assert np.array_equal(goal_controls[:horizon + 1], prefix.controls)
    assert np.max(np.abs(prediction(
        public.ego, goal_controls, public.cfg) - goal_path)) < 1e-8
    witness = dict(
        detail, found=True, complete_static_goal_program=True,
        prefix_candidate_index=-6500, prefix_horizon=horizon,
        parameters=[1.6, 1.2], goal_step=len(goal_controls),
        physical_intervals=len(goal_controls),
        actual_committed_input=np.asarray(current).tolist(),
        lower_speed_reserve_available=True,
        lower_speed_reserve_parameters=[1.2, 1.2],
        lower_speed_reserve_goal_step=reserve_steps,
        task_time_reserve_intervals=public.cfg["max_steps"] - public.tick - reserve_steps,
        reserve_is_static_task_witness=True, reserve_is_dynamic_certificate=False,
        static_margin=min(
            float(public.safety.static_margin(goal_path[:, :2]).min()),
            routes[-1]["static_margin"]),
        source_tick=public.tick, routes=routes)
    program = CompleteHandoffGoalProgram(
        public.tick, goal_path, goal_controls, goal_path, witness,
        max(horizon, 10 if minimum_window is None else int(minimum_window)))
    witness.update(
        minimum_complete_check_window=10 if minimum_window is None else int(minimum_window),
        actual_default_prefix_intervals=horizon,
        actual_check_window_explicit=True,
        stronger_window_requested=minimum_window is not None)
    checked, exact, _ = ConditionalReturnPlan.verify(
        program, public.safety, public.ego, current, public.belief)
    future = propagated(public.belief, public.tick + 1)
    safety = copy(public.safety)
    safety.trees, safety.occupancy = {}, None
    safety.prepare(future, public.map)
    successor, following_path, _ = ConditionalReturnPlan.verify(
        program, safety, goal_path[1], goal_controls[1], future)
    detail.update(current_check=checked, next_check=successor, routes=routes)
    if not checked["valid"] or not successor["valid"]:
        return None, dict(detail, reason="current_or_next_window_rejected")
    margins = public.safety.adjusted(exact[:, None], public.tick)
    following = safety.adjusted(following_path[:, None], public.tick + 1)
    dynamic = min(float(margins[:, 0, 1].min()), float(following[:, 0, 1].min()))
    minimum = min(float(checked["full"]), float(successor["full"]))
    program._deadline_complete_min_margin = minimum
    program._deadline_complete_dynamic_margin = dynamic
    witness.update(
        one_step_renewal_reserve_available=True,
        one_step_renewal_full_margin=successor["full"],
        successor_support_propagated_without_future_observations=True)
    program.completion_witness = witness
    elapsed = (perf_counter() - began) * 1000
    if elapsed > budget_ms:
        return None, dict(detail, reason="completion_budget_exceeded", compute_ms=elapsed)
    return program, dict(
        detail, found=True, reason="complete_queued_default",
        compute_ms=elapsed, checked_minimum_margin=minimum,
        checked_dynamic_margin=dynamic, completion_witness=witness)
