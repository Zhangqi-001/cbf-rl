"""Bounded complete detours with a slower route and next-window reserve."""

from copy import copy
from time import perf_counter
from types import MethodType

import numpy as np

from .conditional_return import ConditionalReturnPlan
from .continuous_handoff_bank import generate
from .fast_heading_guide import query as fast_heading_query
from .nonholonomic_task_path import plan as static_plan
from .reference_handoff_contract import CompleteHandoffGoalProgram
from .scalar_prediction import prediction as scalar_prediction
from src.stage3e.execution import propagated


def propose(public, following_intervals, budget_ms=60., samples=512):
    started = perf_counter()
    assert not any(hasattr(public, name) for name in (
        "target", "hidden_exists", "truth_rng", "script"))
    assert public.belief.detected_ever and 10 <= following_intervals <= 46
    public = copy(public)
    if public.scheduled is not None:
        public.current = np.asarray(public.scheduled["control"]).copy()
        public.scheduled = None
    guide = copy(public.online_guide)
    guide.query = MethodType(fast_heading_query, guide)
    public.online_guide = guide
    attempts, completed = [], []

    def completion(prefix, index):
        h = int(prefix.execution_horizon)
        remaining = budget_ms / 1000 - (perf_counter() - started) - .005
        attempt = dict(index=index, found=False)
        attempts.append(attempt)
        if remaining <= .002:
            attempt["reason"] = "no_time_for_nominal_completion"
            return False
        path, inputs, route = static_plan(
            public.map, prefix.path[h], public.goal, public.cfg, guide,
            settings=dict(
                speed=1.6, primitive_ticks=8, maximum_nodes=8000,
                time_limit_s=min(.025, remaining)),
            initial_control=prefix.controls[h], reintegrator=scalar_prediction)
        attempt["nominal_static_route"] = route
        if path is None:
            attempt["reason"] = "no_complete_nominal_route"
            return False
        if h + len(inputs) > public.cfg["max_steps"] - public.tick:
            attempt["reason"] = "nominal_completion_exceeds_task_time"
            return False
        assert np.array_equal(path[0], prefix.path[h])
        assert np.array_equal(inputs[0], prefix.controls[h])
        controls = np.r_[prefix.controls[:h], inputs]
        exact = np.r_[prefix.path[:h], path]
        rates = np.asarray([
            public.cfg["a_rate"], public.cfg["k_rate"]]) * public.cfg["dt"]
        assert float((np.abs(np.diff(controls, axis=0)) - rates).max()) < 1e-8
        assert exact[-1, 3] == 0.
        assert np.linalg.norm(
            exact[-1, :2] - public.goal) <= public.cfg["goal_radius"]
        reserve_steps = h + len(prefix.static_continuation_controls)
        witness = dict(
            found=True, complete_static_goal_program=True,
            prefix_candidate_index=index, prefix_horizon=h,
            physical_intervals=len(controls),
            static_margin=min(
                float(public.safety.static_margin(exact[:, :2]).min()),
                route["static_margin"]),
            actual_committed_input=public.current.tolist(), chosen=0,
            parameters=[1.6, 1.2], goal_step=len(controls),
            lower_speed_reserve_available=True,
            lower_speed_reserve_goal_step=reserve_steps,
            lower_speed_reserve_parameters=[1.2, 1.2],
            task_time_reserve_intervals=(
                public.cfg["max_steps"] - public.tick - reserve_steps),
            reserve_is_static_task_witness=True,
            reserve_is_dynamic_certificate=False,
            dynamic_certificate=False, persistent_certified=False,
            current_observation_only=True, source_tick=public.tick,
            hidden_truth_used=False, continuation_search=route)
        program = CompleteHandoffGoalProgram(
            public.tick, exact, controls, exact, witness, h)
        # Assess this sequence without replacing it through moving renewal.
        public.safety.prepare(public.belief, public.map)
        current, _, _ = ConditionalReturnPlan.verify(
            program, public.safety, public.ego, public.current, public.belief)
        future = propagated(public.belief, public.tick + 1)
        future_safety = copy(public.safety)
        future_safety.trees, future_safety.occupancy = {}, None
        future_safety.prepare(future, public.map)
        successor, _, _ = ConditionalReturnPlan.verify(
            program, future_safety, exact[1], controls[1], future)
        attempt.update(current_check=current, successor_check=successor)
        if not current["valid"] or not successor["valid"]:
            attempt["reason"] = (
                "current_received_window_rejected" if not current["valid"]
                else "next_propagated_window_rejected")
            return False
        witness.update(
            one_step_renewal_reserve_available=True,
            one_step_renewal_full_margin=successor["full"],
            successor_support_propagated_without_future_observations=True,
            online_choice_rule="first_complete_public_prefix_with_slower_task_"
                               "reserve_and_next_window_feasibility")
        attempt.update(found=True, reason="complete_with_next_window_reserve")
        completed.append(program)
        return True

    _, generation = generate(
        public, following_intervals, maximum=1, samples=samples,
        static_search_s=.025, maximum_static_searches=32,
        keep_static_controls=True, time_budget_ms=max(0., budget_ms - 2.),
        lazy_static_order=True, reintegrator=scalar_prediction,
        candidate_filter=completion, successor_screen=True)
    elapsed = 1000 * (perf_counter() - started)
    program = completed[0] if completed else None
    reason = ("complete_with_next_window_reserve" if program is not None
              else "no_successor_feasible_completion")
    if elapsed > budget_ms:
        program, reason = None, "proposal_budget_exceeded"
    detail = dict(
        found=program is not None, reason=reason, source_tick=public.tick,
        budget_ms=budget_ms, generation_ms=elapsed,
        prefix_generation=generation, completion_attempts=attempts,
        following_intervals=following_intervals,
        hidden_truth_used=False, public_evidence_only=True,
        persistent_certified=False,
        lower_speed_reserve_is_static_task_witness=True,
        successor_uses_only_propagated_current_support=True,
        no_future_observations_or_truth_used=True,
        runtime_acceptance_requires_parent_dispatch=True)
    if program is not None:
        detail["completion_witness"] = program.completion_witness
    return program, detail
