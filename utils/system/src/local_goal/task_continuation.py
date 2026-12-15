"""Prepared goal recourse from the actual retained maneuver and input queue."""

from copy import copy
from time import perf_counter
from types import MethodType

import numpy as np

from .fast_heading_guide import query
from .nonholonomic_task_path import plan as static_plan
from .observation_contingency import (
    WINDOW, ContingentGoalProgram, choose as contingency_choose, clone_safety,
    endpoint_feedback_bank, fresh_windows, prepare as contingency_prepare,
    primary_windows)
from .path_braking_recourse import PrefixPlan
from .scalar_prediction import prediction
from src.stage3e.execution import propagated


def goal_entry_tick(path, tick, goal, radius):
    hits = np.flatnonzero(np.linalg.norm(
        np.asarray(path)[:, :2] - goal, axis=1) < radius)
    return None if not len(hits) else int(tick + hits[0])


def safety_key(safety):
    names = (
        "dt", "vmax", "amin", "amax", "kmax", "a_rate", "k_rate",
        "target_grid", "target_period_steps", "target_max_turn_deg",
        "vehicle_length", "vehicle_width", "safety_margin",
        "target_radius", "initial_cell_radius")
    return id(safety.map), id(safety.occupancy.graph), float(safety.radius), tuple(
        safety.cfg[name] for name in names)


def task_entry_windows(plan, safety, state, current, belief):
    """Check through the unchanged absorbing task-success event."""
    entry = int(plan.completion_witness["task_goal_entry_tick"])
    end = entry - plan.tick
    probe = PrefixPlan(
        plan.tick, plan.path[:end + 1], plan.controls[:end],
        plan.source, plan.first)
    safety.prepare(belief, safety.map)
    check, path, inputs = probe.verify(safety, state, current, belief)
    check = dict(
        check, complete_task_until_original_goal_checked=True,
        original_task_success_tick=entry,
        post_goal_stopped_tail_is_static_witness_only=True)
    if not check["valid"] or path is None or len(inputs) < 3:
        return dict(valid=False, current=check, next=None), path, inputs
    future = propagated(belief, belief.tick + 1)
    checker = clone_safety(safety)
    checker.prepare(future, safety.map)
    following, _, _ = probe.verify(checker, path[1], inputs[1], future)
    return dict(
        valid=bool(following["valid"]), current=check, next=following,
        current_and_next_window=True, two_sequential_windows_checked=False,
        complete_task_until_original_goal_checked=True,
        current_support_propagated_without_future_observations=True), path, inputs


class TaskContinuationProgram(ContingentGoalProgram):
    """Reuse checks only for the identical received state, support and queue."""

    def remember(self, safety, state, current, belief, result):
        fields = (state, current, belief.active, belief.memory, belief.expiry)
        self._task_received_check = (
            belief.tick, safety_key(safety),
            [np.asarray(value).copy() for value in fields], result)

    def verify(self, safety, state, current, belief):
        old = getattr(self, "_task_received_check", None)
        fields = (state, current, belief.active, belief.memory, belief.expiry)
        if (old is not None and old[0] == belief.tick
                and old[1] == safety_key(safety)
                and all(np.array_equal(a, b)
                        for a, b in zip(old[2], fields, strict=True))):
            detail, path, controls = old[3]
            return dict(detail, identical_received_queue_check_reused=True), path, controls
        if self.completion_witness.get("task_terminal_prefix_checked"):
            windows, path, inputs = task_entry_windows(
                self, safety, state, current, belief)
            check = dict(
                windows["current"], valid=windows["valid"],
                contingency_program=True, fresh_windows=windows,
                absolute_check_until=self.completion_witness["task_goal_entry_tick"],
                static_goal_program=True, dynamic_certificate=False,
                persistent_certified=False,
                received_observation_and_actual_queue_used=True)
            result = check, path, inputs
        else:
            result = super().verify(safety, state, current, belief)
        self.remember(safety, state, current, belief, result)
        return result


def received_windows(branch, safety, state, current, belief):
    """Revalidate a prechecked superset at the actual next application state.

    The unchanged occupancy predictor is a union of graph successors. Thus
    subset containment at the same absolute tick persists under its forecasts.
    Reintegration bounds the change in circumcircle and half-interval margins;
    no unseen-support edge, vehicle constraint or forecast tick is removed.
    """
    detail = dict(valid=False, prepared_forecast_containment=False)
    at = belief.tick - branch.tick
    if at != 1:
        return dict(detail, reason="prepared_application_tick_expired"), None, None
    if getattr(branch, "_prepared_safety_key", None) != safety_key(safety):
        return dict(detail, reason="prepared_safety_model_changed"), None, None
    error = np.asarray(state) - branch.path[at]
    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
    state_error = float(np.max(np.abs(error)))
    input_error = float(np.max(np.abs(current - branch.controls[at])))
    if state_error > safety.cfg["stage3e_state_tolerance"] or input_error > 1e-8:
        return dict(
            detail, reason="queue_or_state_incompatible",
            state_error=state_error, committed_input_error=input_error), None, None
    expected = getattr(branch, "_prepared_next_support", None)
    if expected is None or not np.isin(
            belief.active, expected, assume_unique=True).all():
        return dict(detail, reason="received_support_not_in_prepared_forecast"), None, None
    end = min(len(branch.controls), at + 2 * WINDOW + 2)
    terminal = bool(branch.completion_witness.get("task_terminal_prefix_checked"))
    if terminal:
        end = min(
            end, branch.completion_witness["task_goal_entry_tick"] - branch.tick)
    inputs = branch.controls[at:end]
    path = prediction(state, inputs, safety.cfg)
    original = branch.path[at:end + 1]
    displacement = float(np.linalg.norm(path[:, :2] - original[:, :2], axis=1).max())
    speed_error = float(np.max(np.abs(path[:, 3] - original[:, 3])))
    margin_error = displacement + speed_error * safety.cfg["dt"] / 2
    source = branch.preparation_check
    full = min(source["current"]["full"], source["next"]["full"]) - margin_error
    static = min(source["current"]["static"], source["next"]["static"]) - margin_error
    check = dict(
        source["current"], valid=bool(full >= -1e-6),
        reason="prepared_forecast_contains_received_support",
        state_error=state_error, committed_input_error=input_error,
        full=full, static=static, immediate=full,
        end_tick=belief.tick + len(inputs),
        remaining_intervals=len(inputs), next_input=inputs[1].tolist(),
        prepared_forecast_containment=True,
        received_support_edges=len(belief.active),
        prepared_forecast_edges=len(expected),
        reintegration_margin_error_bound=margin_error,
        two_sequential_windows_checked=not terminal,
        complete_task_until_original_goal_checked=terminal,
        prepared_check_end_tick=branch.tick + end,
        source_check_reused_after_actual_queue_and_support_revalidation=True)
    following = dict(
        check, next_input=inputs[min(2, len(inputs) - 1)].tolist())
    windows = dict(
        valid=check["valid"], current=check, next=following,
        current_and_next_window=True,
        two_sequential_windows_checked=not terminal,
        complete_task_until_original_goal_checked=terminal,
        current_support_propagated_without_future_observations=True)
    return windows, path, inputs


def join_future_feedback(public, branch, guide, began, budget_ms):
    """Store the checked next-window feedback, then join its real goal tail."""
    detail = dict(
        found=False, original_feedback_families_reused=True,
        additional_branch_slots=0, future_observations_assumed=False)
    if len(branch.controls) < 2 * WINDOW + 2:
        return None, dict(detail, reason="short_goal_program")
    short = PrefixPlan(
        branch.tick, branch.path[:WINDOW + 2],
        branch.controls[:WINDOW + 1], branch.source, branch.first)
    bank = endpoint_feedback_bank(public, short)
    belief = propagated(public.belief, bank["tick"])
    safety = clone_safety(public.safety)
    safety.prepare(belief, public.map)
    margins = safety.adjusted(bank["states"], belief.tick)
    end = bank["states"][-1]
    target_speed = (public.cfg["target_grid"] * np.sqrt(2)
                    / (public.cfg["target_period_steps"] * public.cfg["dt"]))
    moving = (bank["desired_speed"] > target_speed) & (end[:, 3] > .1)
    terminal = ((np.linalg.norm(end[:, :2] - public.goal, axis=1)
                 <= public.cfg["goal_radius"]) & (end[:, 3] <= .25))
    valid = np.flatnonzero(
        np.isfinite(margins).all(axis=(0, 2))
        & (margins.min(axis=(0, 2)) >= -1e-6) & (moving | terminal))
    detail.update(
        endpoint_tick=bank["tick"], feedback_policies=len(moving),
        valid_feedback_policies=len(valid))
    if not len(valid):
        return None, dict(detail, reason="no_next_window_feedback")
    endpoint = bank["states"][WINDOW, valid]
    vector = public.goal - endpoint[:, :2]
    angle = np.abs(
        (np.arctan2(vector[:, 1], vector[:, 0]) - endpoint[:, 2] + np.pi)
        % (2 * np.pi) - np.pi)
    score = guide.query(endpoint) + 1.5 * angle
    chosen = int(valid[np.argmin(score)])
    remaining = budget_ms / 1000 - (perf_counter() - began) - .004
    if remaining < .003:
        return None, dict(detail, reason="no_time_for_checked_feedback_goal_tail")
    path, inputs, route = static_plan(
        public.map, bank["states"][WINDOW, chosen], public.goal,
        public.cfg, guide,
        settings=dict(
            speed=1.6, time_limit_s=min(.014, remaining), maximum_nodes=2500),
        initial_control=bank["controls"][WINDOW, chosen],
        reintegrator=prediction)
    detail.update(chosen_feedback=chosen, goal_tail=route)
    if path is None:
        return None, dict(detail, reason="no_complete_feedback_goal_tail")
    controls = np.r_[
        branch.controls[:WINDOW], bank["controls"][:WINDOW, chosen], inputs]
    exact = prediction(public.ego, controls, public.cfg)
    entry = goal_entry_tick(
        exact, public.tick, public.goal, public.cfg["goal_radius"])
    if entry is None or entry > public.cfg["max_steps"]:
        return None, dict(detail, reason="original_task_time_exceeded")
    witness = dict(
        branch.completion_witness, goal_step=entry - public.tick,
        task_goal_entry_tick=entry,
        stopped_goal_tick=public.tick + len(controls),
        next_window_feedback_stored_in_executed_inputs=True,
        feedback_handoff_tick=bank["tick"], feedback_policy=chosen,
        task_time_reserve_intervals=(
            public.cfg["max_steps"] - entry),
        completion_improvement_intervals=(
            branch.completion_witness["prior_maneuver_end_tick"]
            - public.tick - len(controls)),
        static_margin=min(
            float(public.safety.static_margin(exact[:, :2]).min()),
            route["static_margin"]),
        parameters=[1.6, "goal_then_checked_feedback_then_goal"])
    program = TaskContinuationProgram(public.tick, exact, controls, witness)
    return program, dict(detail, found=True, reason="stored_feedback_and_goal_tail")


def prepare(public, main, budget_ms=35., offsets=(1,), maximum=3):
    """Replace self-following recourse with an actual state-to-goal search."""
    near_goal = (np.linalg.norm(public.ego[:2] - public.goal)
                 <= public.cfg["vmax"] * public.cfg["dt"] * WINDOW)
    if main is None:
        return contingency_prepare(public, main, budget_ms, offsets, maximum)
    began = perf_counter()
    # Preserve the complete old avoidance bank first. Task continuation is an
    # optional replacement inside the same bank, never a new branch budget.
    branches, avoidance = contingency_prepare(
        public, main, budget_ms, offsets, maximum=maximum)
    public = copy(public)
    public.safety = clone_safety(public.safety)
    at = public.tick - main.tick
    offset = int(offsets[0])
    root = at + offset
    detail = dict(
        source_tick=public.tick, budget_ms=budget_ms, task_continuation=True,
        hidden_truth_used=False, future_sensor_deletions_used=False,
        existing_maneuver_end_tick=main.end_tick,
        branch_communication_ms=0., in_process_preparation=True,
        avoidance_prepared_before_task_search=True,
        avoidance_preparation=avoidance, near_goal=bool(near_goal),
        static_geometry_not_an_executable_certificate=True)
    remaining = budget_ms - 1000 * (perf_counter() - began)
    if (at >= 0 and root + 1 < len(main.controls)
            and remaining >= 8. and (near_goal or public.belief.detected_ever)):
        guide = copy(public.online_guide)
        guide.query = MethodType(query, guide)
        path, controls, route = static_plan(
            public.map, main.path[root], public.goal, public.cfg, guide,
            settings=dict(
                speed=1.6, time_limit_s=min(.014, (remaining - 5.) / 1000),
                maximum_nodes=2500),
            initial_control=main.controls[root], reintegrator=prediction)
        detail["state_to_goal_search"] = route
        if path is not None:
            combined = np.r_[main.controls[at:root], controls]
            end_tick = public.tick + len(combined)
            exact = prediction(public.ego, combined, public.cfg)
            entry = goal_entry_tick(
                exact, public.tick, public.goal, public.cfg["goal_radius"])
            if entry is not None and entry <= public.cfg["max_steps"]:
                witness = dict(
                    found=True, complete_static_goal_program=True,
                    task_continuation=True, source_tick=public.tick,
                    switch_tick=public.tick + offset,
                    common_prefix_intervals=offset,
                    goal_step=entry - public.tick, task_goal_entry_tick=entry,
                    stopped_goal_tick=end_tick,
                    post_goal_stop_witness_retained=True,
                    original_goal_success_predicate_retained=True,
                    task_terminal_prefix_checked=(
                        entry <= public.tick + WINDOW),
                    task_time_reserve_intervals=(
                        public.cfg["max_steps"] - entry),
                    prior_maneuver_end_tick=main.end_tick,
                    completion_improvement_intervals=main.end_tick - end_tick,
                    actual_handoff_state=main.path[root].tolist(),
                    actual_handoff_input=main.controls[root].tolist(),
                    static_margin=route["static_margin"],
                    prepared_before_observation=True,
                    original_reference_rejoin_required=False,
                    parameters=[1.6, "actual_state_to_goal"],
                    dynamic_certificate=False, persistent_certified=False,
                    hidden_truth_used=False)
                branch = TaskContinuationProgram(
                    public.tick, exact, combined, witness)
                if witness["task_terminal_prefix_checked"]:
                    check, _, _ = task_entry_windows(
                        branch, public.safety, public.ego, public.current,
                        public.belief)
                else:
                    check, _, _ = fresh_windows(
                        branch, public.safety, public.ego, public.current,
                        public.belief, window=2 * WINDOW + 1)
                detail["direct_sequential_windows"] = check
                if not check["valid"]:
                    current, _, _ = fresh_windows(
                        branch, public.safety, public.ego, public.current,
                        public.belief)
                    if current["valid"]:
                        branch, joined = join_future_feedback(
                            public, branch, guide, began, budget_ms)
                        detail["joined_future_feedback"] = joined
                        if branch is not None:
                            check, _, _ = fresh_windows(
                                branch, public.safety, public.ego,
                                public.current, public.belief,
                                window=2 * WINDOW + 1)
                if branch is not None and check["valid"]:
                    branch.preparation_check = check
                    branch._prepared_safety_key = safety_key(public.safety)
                    branch._prepared_next_support = propagated(
                        public.belief, public.tick + 1).active.copy()
                    branch.prepared_support = (
                        public.belief.active.copy(), public.belief.memory.copy(),
                        public.belief.expiry.copy(),
                        bool(public.belief.detected_ever))
                    branch.completion_witness.update(
                        source_exact_windows_valid=True,
                        two_sequential_windows_checked=not (
                            branch.completion_witness.get(
                                "task_terminal_prefix_checked", False)),
                        prepared_elapsed_ms=1000 * (perf_counter() - began))
                    if len(branches) < maximum:
                        branches.append(branch)
                    else:
                        # Replace only the least useful stored fallback when
                        # the checked goal entry is earlier than that fallback.
                        def fallback_end(item):
                            witness = getattr(item, "completion_witness", {})
                            return int(witness.get(
                                "task_goal_entry_tick", item.end_tick))
                        replace = max(
                            range(len(branches)), key=lambda i: fallback_end(branches[i]))
                        if entry < fallback_end(branches[replace]):
                            branches[replace] = branch
                            detail["task_branch_replaced_fallback"] = True
            else:
                detail["original_task_time_exceeded"] = True
    elapsed = 1000 * (perf_counter() - began)
    if elapsed > budget_ms:
        branches = []
        detail["reason"] = "preparation_budget_exceeded"
    else:
        detail["reason"] = "prepared" if branches else "no_complete_goal_recourse"
    detail.update(
        generation_ms=elapsed, prepared=len(branches),
        ready_source_windows=sum(b.preparation_check["valid"] for b in branches),
        conditional_geometry=sum(
            not b.preparation_check["valid"] for b in branches))
    return branches, detail


def choose(branches, main, safety, state, current, belief):
    """Retain safety; permit a checked reduction of a whole task window."""
    began = perf_counter()
    if not isinstance(main, ContingentGoalProgram) and not any(
            b.completion_witness.get("task_continuation") for b in branches):
        return contingency_choose(branches, main, safety, state, current, belief)
    primary = primary_windows(main, safety, state, current, belief)
    detail = dict(
        main=primary, checked=[], selected=False, missing=not bool(branches),
        expired=0, incompatible=0, changed_support_rejected=0,
        branch_search_after_failure=False, hidden_truth_used=False)
    good = []
    main_entry = goal_entry_tick(
        main.path[max(0, belief.tick - main.tick):],
        max(belief.tick, main.tick), safety.goal, safety.cfg["goal_radius"])
    for index, branch in enumerate(branches):
        task = branch.completion_witness.get("task_continuation", False)
        entry = branch.completion_witness.get("task_goal_entry_tick")
        terminal_progress = (
            task and entry is not None
            and belief.tick <= entry <= belief.tick + WINDOW
            and (main_entry is None or entry < main_entry))
        if primary["valid"] and (not task or not (
                branch.end_tick + WINDOW <= main.end_tick or terminal_progress)):
            continue
        if task:
            checks, path, inputs = received_windows(
                branch, safety, state, current, belief)
        else:
            checks, path, inputs = fresh_windows(
                branch, safety, state, current, belief)
        detail["checked"].append(dict(index=index, **checks))
        if not checks["valid"]:
            check = checks.get("current", checks)
            detail["expired"] += int("expired" in check.get("reason", ""))
            detail["incompatible"] += int(
                check.get("reason") == "queue_or_state_incompatible")
            detail["changed_support_rejected"] += int(
                check.get("reason") == "received_support_not_in_prepared_forecast")
            continue
        at = belief.tick - branch.tick
        deviation = float(np.linalg.norm(branch.controls[at + 1] - current))
        rank = ((branch.end_tick, deviation, index) if primary["valid"]
                else (deviation, branch.end_tick, index))
        good.append((rank, index, branch, checks, path, inputs, terminal_progress))
    if not good:
        if not isinstance(main, ContingentGoalProgram):
            return contingency_choose(
                [b for b in branches
                 if not b.completion_witness.get("task_continuation")],
                main, safety, state, current, belief)
        return None, dict(
            detail, reason=("main_current_and_next_valid" if primary["valid"]
                            else "no_compatible_checked_branch"),
            recheck_ms=1000 * (perf_counter() - began))
    _, index, branch, windows, path, inputs, terminal = min(
        good, key=lambda item: item[0])
    at = belief.tick - branch.tick
    witness = dict(
        branch.completion_witness, prepared_source_tick=branch.tick,
        activated_tick=belief.tick, goal_step=len(branch.controls) - at)
    task = bool(witness.get("task_continuation"))
    if task:
        witness["goal_step"] = witness["task_goal_entry_tick"] - belief.tick
    cls = TaskContinuationProgram if task else ContingentGoalProgram
    selected = cls(
        belief.tick, branch.path[at:], branch.controls[at:], witness,
        checked_until=min(
            branch.end_tick, belief.tick + WINDOW + 1,
            witness["task_goal_entry_tick"] if witness.get(
                "task_terminal_prefix_checked") else branch.end_tick))
    if task:
        check = dict(
            windows["current"], created_tick=selected.tick,
            plan_id=f"{selected.source}:{selected.tick}",
            contingency_program=True, fresh_windows=windows,
            absolute_check_until=selected.checked_until,
            static_goal_program=True, static_goal_reference_available=True,
            dynamic_certificate=False, persistent_certified=False,
            no_online_branch_search=True,
            received_observation_and_actual_queue_used=True)
        selected.remember(safety, state, current, belief, (check, path, inputs))
    detail.update(
        selected=True, selected_index=index,
        task_continuation_dominates=bool(primary["valid"] and task),
        completion_improvement_intervals=main.end_tick - branch.end_tick,
        actual_goal_entry_tick=witness.get("task_goal_entry_tick"),
        reason=("checked_goal_completion_inside_received_window" if terminal
                else "checked_goal_continuation_saves_full_task_window"
                if primary["valid"] else "prepared_branch_current_and_next_valid"),
        prepared_source_tick=branch.tick,
        preparation_check_valid=branch.preparation_check["valid"],
        recheck_ms=1000 * (perf_counter() - began))
    return selected, detail
