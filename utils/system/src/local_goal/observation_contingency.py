"""Public-observation branches sharing the already dispatched main input.

Geometry is prepared before the observation which may select a branch.
Propagated support is checked during preparation; actual support, the
committed input and both control windows are checked again before activation.
Neither a static goal tail nor a stopping point is an invariant safe set.
"""

from copy import copy
from time import perf_counter
from types import MethodType, SimpleNamespace

import numpy as np

from .conditional_return import ConditionalReturnPlan
from .observed_goal_program import ObservedGoalProgram
from .path_braking_recourse import PrefixPlan
from .path_tracking_native import rollout
from .scalar_prediction import prediction
from src.stage3e.execution import propagated


WINDOW = 25


def clone_safety(safety):
    """Share immutable map/trees, copy every mutable occupancy cache."""
    result = copy(safety)
    result.trees = dict(safety.trees)
    if safety.occupancy is not None:
        result.occupancy = copy(safety.occupancy)
        for name in ("cache", "relative_trees", "terminal_trees",
                     "_local_forecast_signatures", "audit"):
            value = getattr(safety.occupancy, name, None)
            if isinstance(value, dict):
                setattr(result.occupancy, name, dict(value))
        result.occupancy.active = safety.occupancy.active.copy()
    return result


def public_view(env, current=None):
    """In-process allowlist; do not serialize/deep-copy the static graph."""
    belief = copy(env.belief)
    for name in ("active", "memory", "expiry"):
        setattr(belief, name, np.asarray(getattr(env.belief, name)).copy())
    cfg = {k: v for k, v in env.cfg.items() if not any(
        word in k for word in (
            "seed", "cases", "clock_path", "branch_data_maps", "source_sha256"))}
    belief.cfg = cfg
    safety = clone_safety(env.safety)
    safety.cfg = cfg
    if safety.occupancy is not None:
        safety.occupancy.cfg = cfg
    return SimpleNamespace(
        cfg=cfg, tick=env.tick, ego=np.asarray(env.ego).copy(),
        current=np.asarray(env.current if current is None else current).copy(),
        scheduled=None, map=env.map, goal=np.asarray(env.goal).copy(),
        online_reference=np.asarray(env.online_reference),
        online_guide=env.online_guide, belief=belief, safety=safety)


def queue_current(env):
    queued = getattr(env, "scheduled", None)
    if queued is None:
        return np.asarray(env.current)
    error = np.asarray(env.ego) - queued["predicted_state"]
    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
    if np.abs(error).max() > env.cfg["stage3e_state_tolerance"]:
        return None
    return np.asarray(queued["control"])


def endpoint_feedback_bank(public, main):
    """Prepare the preserved rolling controller's families at the main end."""
    from .queue_viability_fast import rollout as turn_rollout

    endpoint = len(main.controls) - 1
    tick = main.tick + endpoint
    if tick - public.tick > WINDOW:
        return None
    state, current = main.path[endpoint], main.controls[endpoint]
    reference = np.asarray(public.online_reference)
    arc = np.r_[0., np.linalg.norm(
        np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    nearest = int(np.linalg.norm(reference[:, :2] - state[:2], axis=1).argmin())
    aim = min(arc[nearest] + 1.2, arc[-1])
    point = np.array([np.interp(aim, arc, reference[:, k]) for k in (0, 1)])
    vector = point - state[:2]
    curve = np.clip(
        2 * np.sin(np.arctan2(vector[1], vector[0]) - state[2])
        / max(np.linalg.norm(vector), .3),
        -public.cfg["kmax"], public.cfg["kmax"])
    speeds = np.unique([0., .5, 1., 1.5, 2., public.cfg["vmax"]])
    curves = np.unique(np.r_[
        np.linspace(-public.cfg["kmax"], public.cfg["kmax"], 9), curve])
    constant = np.asarray([(v, k) for v in speeds for k in curves])
    a = np.repeat(constant[:, None], 6, axis=1)
    turns = np.asarray([
        (v, k1, k2) for v in (.5, 1., 1.5, 2.)
        for k1 in np.linspace(-public.cfg["kmax"], public.cfg["kmax"], 5)
        for k2 in np.linspace(-public.cfg["kmax"], public.cfg["kmax"], 5)])
    b = np.zeros((len(turns), 6, 2))
    b[:, :, 0] = turns[:, 0, None]
    b[:, 0, 1], b[:, 1, 1] = turns[:, 1], turns[:, 2]
    targets = np.r_[a, b]
    native = SimpleNamespace(
        cfg=public.cfg, ego=state, current=current,
        safety=SimpleNamespace(steps=46))
    states, controls = turn_rollout(native, targets)
    return dict(
        tick=tick, states=states[:WINDOW + 3],
        controls=controls[:WINDOW + 2],
        desired_speed=np.r_[constant[:, 0], turns[:, 0]],
        family="preserved_rolling_constant_and_two_turn_feedback",
        original_queue_state=state.copy(),
        original_committed_input=current.copy())


def check_endpoint(bank, safety, belief):
    """Recheck prepared endpoint policies using only today's propagated support."""
    if bank["tick"] < belief.tick:
        return dict(checked=False, reason="endpoint_already_passed")
    future = propagated(belief, bank["tick"])
    checker = clone_safety(safety)
    checker.prepare(future, safety.map)
    margins = checker.adjusted(bank["states"], future.tick)
    end = bank["states"][-1]
    terminal = ((np.linalg.norm(end[:, :2] - safety.goal, axis=1)
                 <= safety.cfg["goal_radius"]) & (end[:, 3] <= .25))
    target_speed = (safety.cfg["target_grid"] * np.sqrt(2)
                    / (safety.cfg["target_period_steps"] * safety.cfg["dt"]))
    moving = (bank["desired_speed"] > target_speed) & (end[:, 3] > .1)
    valid = (np.isfinite(margins).all(axis=(0, 2))
             & (margins.min(axis=(0, 2)) >= -1e-6) & (moving | terminal))
    return dict(
        checked=True, endpoint_tick=bank["tick"], candidates=len(valid),
        valid=int(valid.sum()), family=bank["family"],
        future_support_from_current_observation_only=True,
        new_controls_searched=False, persistent_certified=False)


def fresh_windows(plan, safety, state, current, belief, window=WINDOW,
                  next_safety=None):
    """No renewal search: check the stored inputs at actual absolute clocks."""
    probe = PrefixPlan(plan.tick, plan.path, plan.controls, plan.source, plan.first)
    probe.window = int(window)
    index = belief.tick - plan.tick
    if index < 0 or index + 1 >= len(plan.controls):
        check, path, inputs = ConditionalReturnPlan.verify(
            probe, safety, state, current, belief)
        return dict(valid=False, current=check, next=None), path, inputs
    safety.prepare(belief, safety.map)
    check, path, inputs = ConditionalReturnPlan.verify(
        probe, safety, state, current, belief)
    if not check["valid"] or path is None or len(inputs) < 3:
        return dict(valid=False, current=check, next=None), path, inputs
    terminal_goal = (plan.path[-1, 3] == 0. and
                     np.linalg.norm(plan.path[-1, :2] - safety.goal)
                     <= safety.cfg["goal_radius"])
    if len(plan.controls) < index + window + 2 and not terminal_goal:
        return dict(
            valid=False,
            current=dict(check, valid=False, reason="missing_next_window_inputs"),
            next=None), path, inputs
    future = propagated(belief, belief.tick + 1)
    if next_safety is None:
        next_safety = clone_safety(safety)
        next_safety.prepare(future, safety.map)
    following, _, _ = ConditionalReturnPlan.verify(
        probe, next_safety, path[1], inputs[1], future)
    return dict(
        valid=bool(following["valid"]), current=check, next=following,
        current_and_next_window=True,
        current_support_propagated_without_future_observations=True), path, inputs


def detour_branches(public, main, root, belief, future_safety, next_safety,
                    began, budget_ms):
    """Turn out of a threatened corridor, then construct an exact goal tail."""
    from .fast_heading_guide import query
    from .nonholonomic_task_path import plan as static_plan
    from .queue_viability_fast import rollout as turn_rollout

    index = public.tick - main.tick
    common = np.asarray(main.controls[index:root])
    native = SimpleNamespace(
        cfg=public.cfg, ego=main.path[root], current=main.controls[root],
        safety=SimpleNamespace(steps=46, goal=public.goal))
    pairs = [(v, k) for v in (1.2, public.cfg["vmax"])
             for k in np.linspace(-public.cfg["kmax"], public.cfg["kmax"], 5)]
    targets = np.repeat(np.asarray(pairs)[:, None], 6, axis=1)
    states, controls = turn_rollout(native, targets)
    margins = future_safety.adjusted(states[:WINDOW + 3], belief.tick)
    ids = np.flatnonzero(
        np.isfinite(margins).all(axis=(0, 2))
        & (margins.min(axis=(0, 2)) >= -1e-6))
    detail = dict(turning_policies=len(pairs), dynamically_valid=len(ids),
                  task_searches=[], source_tick=public.tick)
    branches = []
    guide = copy(public.online_guide)
    guide.query = MethodType(query, guide)
    ordered = sorted(map(int, ids), key=lambda j:
                     float(guide.query(states[WINDOW, j:j + 1])[0]))
    for j in ordered:
        remaining = budget_ms / 1000 - (perf_counter() - began) - .003
        if remaining < .003:
            break
        path, inputs, route = static_plan(
            public.map, states[WINDOW, j], public.goal, public.cfg, guide,
            settings=dict(time_limit_s=min(.014, remaining),
                          maximum_nodes=2500),
            initial_control=controls[WINDOW, j], reintegrator=prediction)
        detail["task_searches"].append(route)
        if path is None:
            continue
        combined = np.r_[common, controls[:WINDOW, j], inputs]
        if len(combined) > public.cfg["max_steps"] - public.tick:
            route["original_task_time_exceeded"] = True
            continue
        exact = prediction(public.ego, combined, public.cfg)
        witness = dict(
            found=True, complete_static_goal_program=True,
            source_tick=public.tick, switch_tick=belief.tick,
            common_prefix_intervals=len(common), parameters=pairs[j],
            goal_step=len(combined), detour_then_exact_task_tail=True,
            static_margin=min(route["static_margin"],
                              float(margins[:, j, 0].min())),
            prepared_before_observation=True, dynamic_certificate=False,
            persistent_certified=False, hidden_truth_used=False,
            condition="primary_continuation_loses_received_window_feasibility")
        branch = ContingentGoalProgram(public.tick, exact, combined, witness)
        checked, _, _ = fresh_windows(
            branch, public.safety, public.ego, public.current, public.belief,
            next_safety=next_safety)
        ready_ms = (perf_counter() - began) * 1000
        if ready_ms > budget_ms:
            break
        if not checked["valid"]:
            continue
        branch.preparation_check = checked
        branch.prepared_support = (
            public.belief.active.copy(), public.belief.memory.copy(),
            public.belief.expiry.copy(), bool(public.belief.detected_ever))
        branch.completion_witness.update(
            prepared_elapsed_ms=ready_ms, source_exact_windows_valid=True)
        branches.append(branch)
        break  # Return the first fully checked task-capable detour.
    return branches, detail


class ContingentGoalProgram(ObservedGoalProgram):
    """An executable goal program with a finite, freshly checked remainder."""

    is_reference_handoff_goal_program = True
    is_verified_completion_contract = True

    def __init__(self, tick, path, controls, witness, checked_until=None):
        PrefixPlan.__init__(self, tick, path, controls,
                            "observation_contingency", "prepared_feedback_branch")
        self.window = WINDOW
        self.reference = np.asarray(path).copy()
        self.continuation_reference = self.reference
        self.completion_witness = dict(witness)
        self.continuation_detail = dict(witness)
        self.stopping_backup_enabled = False
        self.moving_renewal = False
        self.checked_until = checked_until

    def verify(self, safety, state, current, belief):
        windows, path, inputs = fresh_windows(
            self, safety, state, current, belief, self.window)
        check = dict(windows["current"])
        if windows["valid"]:
            self.checked_until = min(
                self.end_tick, belief.tick + self.window + 1)
        elif self.checked_until is not None and belief.tick < self.checked_until - 1:
            end = min(len(self.controls), self.checked_until - self.tick)
            remainder = PrefixPlan(
                self.tick, self.path[:end + 1], self.controls[:end],
                self.source, self.first)
            check, path, inputs = remainder.verify(
                safety, state, current, belief)
            check = dict(check, absolute_remainder_only=True)
        else:
            check.update(valid=False, reason="no_current_complete_window_or_remainder")
        check.update(
            contingency_program=True, fresh_windows=windows,
            absolute_check_until=self.checked_until,
            static_goal_program=True,
            static_goal_reference_available=True,
            dynamic_certificate=False, persistent_certified=False,
            no_online_branch_search=True,
            received_observation_and_actual_queue_used=True)
        return check, path, inputs


def prepare(public, main, budget_ms=35., offsets=(1,), maximum=3):
    """Prepare a small feedback family at future roots of the actual main."""
    assert not any(hasattr(public, key) for key in
                   ("target", "hidden_exists", "truth_rng", "script"))
    began = perf_counter()
    branches, attempts = [], []
    public = copy(public)
    public.scheduled = None
    public.safety = clone_safety(public.safety)
    reference = np.asarray(public.online_reference)
    detail = dict(
        source_tick=int(public.tick), budget_ms=budget_ms,
        source_detected=bool(public.belief.detected_ever),
        attempts=attempts, hidden_truth_used=False,
        future_sensor_deletions_used=False,
        static_geometry_not_an_executable_certificate=True,
        branch_communication_ms=0., in_process_preparation=True)
    if main is None or reference.ndim != 2:
        return [], dict(detail, reason="no_selected_main_reference", generation_ms=0.)
    index = public.tick - main.tick
    if index < 0 or index + 2 >= len(main.controls):
        return [], dict(detail, reason="main_too_short", generation_ms=0.)
    next_belief = propagated(public.belief, public.tick + 1)
    next_safety = clone_safety(public.safety)
    next_safety.prepare(next_belief, public.map)
    for offset in offsets:
        if (perf_counter() - began) * 1000 >= budget_ms - 2.:
            break
        root = index + int(offset)
        if root + 1 >= len(main.controls):
            continue
        remaining = public.cfg["max_steps"] - public.tick - offset
        if remaining <= WINDOW + 2:
            continue
        belief = propagated(public.belief, public.tick + offset)
        native = SimpleNamespace(
            cfg=public.cfg, ego=main.path[root], current=main.controls[root],
            safety=SimpleNamespace(steps=remaining - 1, goal=public.goal))
        pairs = [(speed, lookahead, -1)
                 for speed in (.6, 1.2, 1.6, 2.)
                 for lookahead in (.8, 1.2, 1.8)]
        # Inspect a full next feedback window before spending on long goal
        # rollouts. This also exposes a short main whose current prefix can
        # pass while every stored task-following continuation is blocked.
        preview_native = copy(native)
        preview_native.safety = SimpleNamespace(steps=46, goal=public.goal)
        preview_states, preview_controls = rollout(
            preview_native, reference, pairs)
        if belief.tick == next_belief.tick:
            future_safety = next_safety
        else:
            future_safety = clone_safety(public.safety)
            future_safety.prepare(belief, public.map)
        preview_margins = future_safety.adjusted(
            preview_states[:WINDOW + 3], belief.tick)
        preview_valid = (
            np.isfinite(preview_margins).all(axis=(0, 2))
            & (preview_margins.min(axis=(0, 2)) >= -1e-6))
        if not preview_valid.any():
            detours, detour_detail = detour_branches(
                public, main, root, belief, future_safety, next_safety,
                began, budget_ms)
            attempts.append(dict(
                switch_tick=belief.tick, task_following_windows_valid=0,
                detour=detour_detail))
            if detours:
                endpoint = endpoint_feedback_bank(public, main)
                for branch in detours:
                    branch.prepared_endpoint_feedback = endpoint
                if (perf_counter() - began) * 1000 > budget_ms:
                    break
                branches.extend(detours)
                break
        if (perf_counter() - began) * 1000 >= budget_ms - 2.:
            break
        states, controls = rollout(native, reference, pairs)
        static = public.safety.static_margin(states[:, :, :2]).reshape(
            states.shape[:2])
        static -= states[:, :, 3].max(axis=0)[None] * public.cfg["dt"] / 2
        distances = np.linalg.norm(states[:, :, :2] - public.goal, axis=-1)
        stopped_goal = (distances <= public.cfg["goal_radius"]) & (
            states[:, :, 3] == 0.)
        complete = (np.isfinite(static).all(axis=0)
                    & (static.min(axis=0) >= -1e-6) & stopped_goal.any(axis=0))
        ids = np.flatnonzero(complete)
        dynamic = future_safety.adjusted(states[:WINDOW + 3], belief.tick)
        dynamic_valid = (np.isfinite(dynamic).all(axis=(0, 2))
                         & (dynamic.min(axis=(0, 2)) >= -1e-6))
        attempt = dict(
            switch_tick=belief.tick, feedback_paths=len(pairs),
            static_complete=int(complete.sum()),
            propagated_window_valid=int((complete & dynamic_valid).sum()))
        attempts.append(attempt)
        # Different speed/lookahead feedback policies, selected using geometry
        # and task time only. No outcome critic, hidden actor or task key.
        ordered = sorted(map(int, ids), key=lambda j: (
            not dynamic_valid[j], int(stopped_goal[:, j].argmax()),
            -float(static[:, j].min())))
        for j in ordered:
            if (perf_counter() - began) * 1000 >= budget_ms - .5:
                break
            goal_index = int(stopped_goal[:, j].argmax())
            tail_inputs = controls[:goal_index, j]
            common = np.asarray(main.controls[index:root])
            combined = np.r_[common, tail_inputs]
            exact = prediction(public.ego, combined, public.cfg)
            if (len(combined) < offset + WINDOW + 2
                    or exact[-1, 3] != 0.
                    or np.linalg.norm(exact[-1, :2] - public.goal)
                    > public.cfg["goal_radius"]):
                continue
            witness = dict(
                found=True, complete_static_goal_program=True,
                source_tick=public.tick, switch_tick=belief.tick,
                common_prefix_intervals=offset,
                parameters=pairs[j], goal_step=len(combined),
                static_margin=float(static[:, j].min()),
                prepared_before_observation=True,
                source_dynamic_window_valid=bool(dynamic_valid[j]),
                condition=("current_and_next_received_window"
                           if dynamic_valid[j] else
                           "changed_legal_observation_then_full_recheck"),
                dynamic_certificate=False, persistent_certified=False,
                hidden_truth_used=False)
            branch = ContingentGoalProgram(
                public.tick, exact, combined, witness)
            # Native proposal safety never substitutes for reintegration and
            # the unchanged body/interval occupancy check.
            source_check, _, _ = fresh_windows(
                branch, public.safety, public.ego, public.current, public.belief,
                next_safety=next_safety)
            ready_ms = (perf_counter() - began) * 1000
            if ready_ms > budget_ms:
                break
            witness["source_exact_windows_valid"] = source_check["valid"]
            witness["prepared_elapsed_ms"] = ready_ms
            branch.completion_witness.update(witness)
            branch.preparation_check = source_check
            branch.prepared_support = (
                public.belief.active.copy(), public.belief.memory.copy(),
                public.belief.expiry.copy(), bool(public.belief.detected_ever))
            branches.append(branch)
            if len(branches) >= maximum:
                break
        if len(branches) >= maximum:
            break
    elapsed = (perf_counter() - began) * 1000
    detail.update(
        generation_ms=elapsed, prepared=len(branches),
        ready_source_windows=sum(b.preparation_check["valid"] for b in branches),
        conditional_geometry=sum(not b.preparation_check["valid"] for b in branches),
        reason="prepared" if branches else (
            "preparation_budget_exceeded" if elapsed > budget_ms
            else "no_complete_feedback_branch"))
    return branches, detail


def primary_windows(main, safety, state, current, belief):
    if main is None:
        return dict(valid=False, reason="missing_main")
    # Fixed stored primary inputs, without ObservedGoalProgram's renewal
    # search or any mutation of the online primary.
    index = belief.tick - main.tick
    if index < 0 or index + 2 >= len(main.controls):
        return dict(valid=False, reason="main_expired")
    window = min(WINDOW, len(main.controls) - index - 2)
    return fresh_windows(main, safety, state, current, belief, window)[0]


def choose(branches, main, safety, state, current, belief):
    """Keep a viable main; select only a precomputed, fully rechecked branch."""
    began = perf_counter()
    primary = primary_windows(main, safety, state, current, belief)
    detail = dict(
        main=primary, checked=[], selected=False,
        missing=not bool(branches), expired=0, incompatible=0,
        changed_support_rejected=0,
        branch_search_after_failure=False, hidden_truth_used=False)
    if primary["valid"]:
        # Failure of straight task tracking is not failure of the main.
        # Its endpoint may retain a turning/escape feedback continuation.
        endpoint = next((getattr(b, "prepared_endpoint_feedback", None)
                         for b in branches
                         if getattr(b, "prepared_endpoint_feedback", None)), None)
        missing_window = (main is not None and
                          len(main.controls) - (belief.tick - main.tick)
                          < WINDOW + 2)
        if endpoint is not None and missing_window:
            checked_endpoint = check_endpoint(endpoint, safety, belief)
            primary["endpoint_feedback"] = checked_endpoint
            if checked_endpoint["checked"] and not checked_endpoint["valid"]:
                primary.update(valid=False,
                               reason="main_endpoint_has_no_prepared_feedback_window")
        if primary["valid"]:
            return None, dict(detail, reason="main_current_and_next_valid",
                              recheck_ms=(perf_counter() - began) * 1000)
    good = []
    for i, branch in enumerate(branches):
        prepared = getattr(branch, "prepared_support", None)
        changed = prepared is None or any(
            not np.array_equal(a, b) for a, b in zip(
                prepared[:3], (belief.active, belief.memory, belief.expiry)))
        changed |= prepared is not None and prepared[3] != bool(belief.detected_ever)
        if not branch.preparation_check["valid"] and not changed:
            continue
        checks, _, _ = fresh_windows(branch, safety, state, current, belief)
        check = checks["current"]
        detail["checked"].append(dict(index=i, **checks))
        if check["reason"] == "expired":
            detail["expired"] += 1
        elif check["reason"] == "queue_or_state_incompatible":
            detail["incompatible"] += 1
        elif not checks["valid"]:
            detail["changed_support_rejected"] += 1
        if checks["valid"]:
            # Avoid an unnecessary geometric detour; break ties by task time.
            index = belief.tick - branch.tick
            deviation = np.linalg.norm(
                branch.controls[index + 1] - np.asarray(current))
            good.append((deviation, len(branch.controls) - index, i, branch))
    if not good:
        return None, dict(detail, reason="no_compatible_checked_branch",
                          recheck_ms=(perf_counter() - began) * 1000)
    _, _, selected, original = min(good, key=lambda value: value[:3])
    index = belief.tick - original.tick
    witness = dict(original.completion_witness,
                   prepared_source_tick=original.tick,
                   activated_tick=belief.tick,
                   goal_step=len(original.controls) - index)
    plan = ContingentGoalProgram(
        belief.tick, original.path[index:], original.controls[index:], witness,
        checked_until=min(original.end_tick, belief.tick + WINDOW + 1))
    detail.update(
        selected=True, selected_index=selected,
        reason="prepared_branch_current_and_next_valid",
        prepared_source_tick=original.tick,
        preparation_check_valid=original.preparation_check["valid"],
        recheck_ms=(perf_counter() - began) * 1000)
    return plan, detail
