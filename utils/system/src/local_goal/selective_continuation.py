"""Retain the actual old contract until its checked obligations fail."""

from time import perf_counter

import numpy as np

from .observation_contingency import (
    WINDOW, ContingentGoalProgram, fresh_windows, primary_windows)
from .observed_goal_program import ObservedGoalProgram
from .task_continuation import (
    TaskContinuationProgram, goal_entry_tick, prepare, received_windows)


def eligibility(main, primary, safety, belief):
    """Missing feedback samples and a faster alternative prove no failure."""
    entry = None
    if main is not None:
        at = max(0, belief.tick - main.tick)
        entry = goal_entry_tick(
            main.path[at:], max(belief.tick, main.tick),
            safety.goal, safety.cfg["goal_radius"])
    detail = dict(
        eligible=False, main_goal_entry_tick=entry,
        original_task_deadline=int(safety.cfg["max_steps"]),
        target_was_exposed=bool(belief.detected_ever),
        exposure_alone_is_not_a_switch_trigger=True,
        endpoint_sample_failure_is_not_a_switch_trigger=True)
    if main is None:
        return dict(detail, eligible=True, reason="old_contract_inactive")
    for name in ("current", "next"):
        check = primary.get(name) or {}
        if (check.get("valid") is False and check.get("reason") in (
                "updated_support", "queue_or_state_incompatible",
                "input_constraint")):
            return dict(
                detail, eligible=True, reason=f"old_{name}_window_rejected",
                failed_check_reason=check["reason"])
    # A short feedback prefix does not promise a full task path. Only an
    # actual complete goal program can lose its declared arrival obligation.
    if isinstance(main, ObservedGoalProgram) and (
            entry is None or entry > safety.cfg["max_steps"]):
        return dict(
            detail, eligible=True,
            reason="old_complete_program_has_no_timely_goal_entry")
    return dict(
        detail, reason=("old_current_and_next_valid" if primary["valid"]
                        else "short_prefix_renewal_left_to_old_controller"))


def choose(branches, main, safety, state, current, belief):
    """Check the live plan and queue before considering precomputed recourse."""
    began = perf_counter()
    primary = primary_windows(main, safety, state, current, belief)
    gate = eligibility(main, primary, safety, belief)
    detail = dict(
        main=primary, eligibility=gate, checked=[], selected=False,
        missing=not bool(branches), expired=0, incompatible=0,
        changed_support_rejected=0, selective_continuation=True,
        branch_search_after_failure=False, hidden_truth_used=False)
    if not gate["eligible"]:
        return None, dict(
            detail, reason=gate["reason"],
            recheck_ms=1000 * (perf_counter() - began))
    good = []
    for index, branch in enumerate(branches):
        at = belief.tick - branch.tick
        if at != 1 or at + 1 >= len(branch.controls):
            detail["expired"] += 1
            continue
        entry = goal_entry_tick(
            branch.path[at:], belief.tick, safety.goal, safety.cfg["goal_radius"])
        if entry is None or entry > safety.cfg["max_steps"]:
            continue
        task = bool(branch.completion_witness.get("task_continuation"))
        windows, path, inputs = (
            received_windows(branch, safety, state, current, belief) if task
            else fresh_windows(branch, safety, state, current, belief))
        detail["checked"].append(dict(index=index, **windows))
        if not windows["valid"]:
            check = windows.get("current", windows)
            detail["incompatible"] += int(
                check.get("reason") == "queue_or_state_incompatible")
            detail["changed_support_rejected"] += int(
                check.get("reason") == "received_support_not_in_prepared_forecast")
            continue
        deviation = float(np.linalg.norm(branch.controls[at + 1] - current))
        # Preserve the existing safety-fallback ordering. Deadline failure
        # instead requires a timely task path, ranked by real goal entry.
        rank = ((entry, deviation, index) if "timely_goal" in gate["reason"]
                else (deviation, entry, index))
        good.append((rank, index, branch, windows, path, inputs, entry))
    if not good:
        return None, dict(
            detail, reason="no_compatible_checked_branch",
            recheck_ms=1000 * (perf_counter() - began))
    _, index, branch, windows, path, inputs, entry = min(
        good, key=lambda item: item[0])
    at = belief.tick - branch.tick
    witness = dict(
        branch.completion_witness, prepared_source_tick=branch.tick,
        activated_tick=belief.tick, goal_step=entry - belief.tick,
        task_goal_entry_tick=entry, selective_takeover_reason=gate["reason"])
    task = bool(witness.get("task_continuation"))
    cls = TaskContinuationProgram if task else ContingentGoalProgram
    selected = cls(
        belief.tick, branch.path[at:], branch.controls[at:], witness,
        checked_until=min(
            branch.end_tick, belief.tick + WINDOW + 1,
            entry if witness.get("task_terminal_prefix_checked") else branch.end_tick))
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
        reason="eligible_prepared_branch_current_and_next_valid",
        actual_goal_entry_tick=entry, prepared_source_tick=branch.tick,
        preparation_check_valid=branch.preparation_check["valid"],
        recheck_ms=1000 * (perf_counter() - began))
    return selected, detail
