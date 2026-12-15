"""Continuous full-window motions screened for a viable task handoff."""

from copy import copy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.stats import qmc

from .path_braking_recourse import PrefixPlan
from .queue_viability_fast import rollout
from .reference_handoff_contract import ReferenceHandoffPlan


def generate(public, following_intervals, maximum=12, samples=512,
             static_search_s=.04, maximum_static_searches=32,
             keep_static_controls=False, time_budget_ms=None,
             lazy_static_order=False, reintegrator=None,
             candidate_filter=None, successor_screen=False,
             successor_subset=False, escape_speed_families=False,
             feedback_turn_basis=False):
    from .mobile_admission import lawful_view
    from .nonholonomic_task_path import plan as task_path

    assert 10 <= following_intervals <= 46
    assert samples >= 32 and samples & (samples - 1) == 0
    assert public.belief.detected_ever
    started = perf_counter()
    current = public.scheduled["control"] if public.scheduled is not None else public.current
    view = lawful_view(public, public.ego, current, public.belief)
    unit = qmc.Sobol(12, scramble=False).random_base2(int(np.log2(samples)))
    targets = np.empty((samples, 6, 2))
    targets[..., 0] = .15 + 1.45 * unit[:, :6]
    # Later slow knots allow turning or braking before a geometrically safe
    # prefix enters a non-recoverable high-speed endpoint.
    targets[:, 2:4, 0] *= .65
    targets[:, 4:, 0] *= .4
    targets[..., 1] = (2. * unit[:, 6:] - 1.) * public.cfg["kmax"]
    escape_ids = np.flatnonzero(unit[:, 0] >= .75) if escape_speed_families else []
    if len(escape_ids):
        # Retain the original braking family for three quarters of the same
        # samples. The remaining family can preserve speed or accelerate out
        # of an approaching actor's corridor, then uses the same slow tail.
        # All actual accelerations, speed limits and checks remain identical.
        targets[escape_ids, :4, 0] = (
            .15 + (public.cfg["vmax"] - .15) * unit[escape_ids, :4])
    feedback_samples = 0
    if feedback_turn_basis:
        from .deadline_maneuver_basis import include_feedback_turns
        targets, feedback_samples = include_feedback_turns(public, targets)
    native = SimpleNamespace(
        cfg=public.cfg, ego=public.ego, current=np.asarray(current),
        safety=SimpleNamespace(steps=46))
    states, controls = rollout(native, targets)
    successor_sample = states[1:following_intervals + 3]
    states = states[:following_intervals + 2]
    controls = controls[:following_intervals + 1]
    public.safety.prepare(public.belief, public.map)
    margins = public.safety.adjusted(states, public.tick)
    valid = np.flatnonzero(
        np.isfinite(margins).all(axis=(0, 2))
        & (margins.min(axis=(0, 2)) >= -1e-6))
    current_valid_count = len(valid)
    if successor_screen:
        from src.stage3e.execution import propagated
        future = propagated(public.belief, public.tick + 1)
        successor_safety = copy(public.safety)
        successor_safety.trees, successor_safety.occupancy = {}, None
        successor_safety.prepare(future, public.map)
        # The sampled next-window extension is an outcome-free generation
        # screen. The assembled static continuation can have a different last
        # command, so its exact next window is checked again after assembly.
        subset = bool(successor_subset and len(valid))
        successor_margins = successor_safety.adjusted(
            successor_sample[:, valid] if subset else successor_sample,
            public.tick + 1)
        successor_valid = (
            np.isfinite(successor_margins).all(axis=(0, 2))
            & (successor_margins.min(axis=(0, 2)) >= -1e-6))
        valid = valid[successor_valid] if subset else valid[successor_valid[valid]]
    # This is the actual state/current pair at the final prefix decision
    # boundary. The last control remains committed through that boundary.
    endpoint = states[following_intervals]
    terminal_control = controls[following_intervals]
    goal_vector = public.goal - endpoint[:, :2]
    goal_angle = np.arctan2(goal_vector[:, 1], goal_vector[:, 0])
    angle = np.abs((goal_angle - endpoint[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    distance = np.linalg.norm(goal_vector, axis=1)
    task = public.online_guide.query(endpoint)
    task = np.where(np.isfinite(task), task, distance + 40.)
    scores = task + 1.5 * angle + .5 * endpoint[:, 3]
    vectors = np.c_[
        controls[1:].transpose(1, 0, 2).reshape(samples, -1)
        / np.tile([3., .65], following_intervals),
        endpoint[:, 3], np.sin(endpoint[:, 2]), np.cos(endpoint[:, 2])]
    def static_order():
        ordered = []
        remaining = list(map(int, valid))
        while remaining and len(ordered) < maximum_static_searches:
            if not ordered or len(ordered) % 3 == 0:
                chosen = min(remaining, key=lambda index: scores[index])
            else:
                chosen = max(remaining, key=lambda index: min(
                    np.linalg.norm(vectors[index] - vectors[previous])
                    for previous in ordered))
            ordered.append(chosen)
            remaining.remove(chosen)
            yield chosen

    ordered = static_order() if lazy_static_order else list(static_order())
    proposals, searches = [], []
    for index in ordered:
        remaining_s = (None if time_budget_ms is None else
                       time_budget_ms / 1000 - (perf_counter() - started))
        if remaining_s is not None and remaining_s <= .002:
            break
        reference, continuation, detail = task_path(
            view.map, endpoint[index], view.safety.goal, public.cfg, public.online_guide,
            settings=dict(
                speed=1.2, primitive_ticks=8, maximum_nodes=4000,
                time_limit_s=static_search_s if remaining_s is None
                    else min(static_search_s, remaining_s)),
            initial_control=terminal_control[index], reintegrator=reintegrator)
        detail.update(
            continuous_sample_index=index,
            handoff_state=endpoint[index].tolist(),
            handoff_current=terminal_control[index].tolist())
        searches.append(detail)
        if reference is None:
            continue
        if following_intervals + len(continuation) > public.cfg["max_steps"] - public.tick:
            detail["rejected_for_task_budget"] = True
            continue
        prefix = PrefixPlan(
            public.tick, states[:, index], controls[:, index],
            "continuous_handoff_prefix", str(index))
        prefix.execution_horizon = following_intervals
        combined = np.r_[states[:following_intervals, index], reference]
        recovery = ReferenceHandoffPlan(prefix, combined, detail)
        if keep_static_controls:
            recovery.static_continuation_path = np.asarray(reference).copy()
            recovery.static_continuation_controls = np.asarray(continuation).copy()
        check, exact, _ = recovery.verify(
            public.safety, public.ego, current, public.belief)
        assert check["valid"] and np.max(np.abs(exact - recovery.path)) < 1e-8
        if candidate_filter is not None and not candidate_filter(recovery, -5000-index):
            detail["rejected_for_completion_contract"] = True
            continue
        proposals.append(dict(index=-5000-index, plan=recovery, check=check))
        if len(proposals) >= maximum:
            break
    return proposals, dict(
        source_tick=public.tick, following_intervals=following_intervals,
        continuous_rollouts=samples, full_window_valid=len(valid),
        escape_speed_family_samples=len(escape_ids),
        feedback_turn_family_samples=feedback_samples,
        initial_current_window_valid=current_valid_count,
        successor_sample_extension_screen=successor_screen,
        successor_subset_screen=successor_subset,
        successor_checked_samples=(current_valid_count if successor_screen
                                   and successor_subset and current_valid_count
                                   else samples if successor_screen else 0),
        static_searches=searches, task_handoff_candidates=len(proposals),
        generation_ms=1000 * (perf_counter() - started),
        public_state_map_and_received_belief_only=True,
        original_control_rate_and_full_window_checks=True,
        fixed_outcome_independent_sampling_sequence=True,
        hidden_truth_used=False, persistent_certified=False,
        static_goal_reference_is_not_a_dynamic_certificate=True)
