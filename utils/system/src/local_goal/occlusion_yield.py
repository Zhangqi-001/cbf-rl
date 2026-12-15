"""Rate-limited braking/crawling options with observation-conditioned handoff.

These options do not require a geometric return to an old reference. The
existing conditional-plan executor rechecks each received observation window
and releases the option immediately on positive detection.
"""

from time import perf_counter

import numpy as np

from .conditional_return import ConditionalReturnPlan
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction


class OcclusionYieldPlan(ConditionalReturnPlan):
    def verify(self, safety, state, current, belief):
        detail, path, controls = super().verify(safety, state, current, belief)
        detail.update(
            finite_scope="observation_conditioned_yield",
            stopped_tail_static_checked=True,
            full_dynamic_stopped_tail_valid=self.full_dynamic_stopped_tail_valid,
            geometric_reference_rejoin_required=False,
            handoff_on_positive_detection=True,
            persistent_certified=False)
        return detail, path, controls


def candidate_bank(view, maximum=8, dwell_ticks=5):
    began = perf_counter()
    cfg = view.cfg
    assert maximum > 0 and dwell_ticks >= 0
    profiles = [(0., 0)] + [
        (speed, duration) for speed in (.4, .8, 1.2)
        for duration in (5, 10, 15)]
    turns = np.linspace(-cfg["kmax"], cfg["kmax"], 9)
    parameters = [(speed, duration, curvature) for speed, duration in profiles
        for curvature in turns]
    count, intervals = len(parameters), 46
    states = np.empty((intervals + 1, count, 4))
    controls = np.empty((intervals, count, 2))
    states[0], controls[0] = view.ego, view.current
    states[1] = move_batch(states[0], controls[0], cfg["dt"], cfg["vmax"])
    speed, duration, curvature = np.asarray(parameters).T
    rates = np.asarray([cfg["a_rate"], cfg["k_rate"]]) * cfg["dt"]
    for step in range(1, intervals):
        target_speed = np.where(step <= duration, speed, 0.)
        acceleration = np.clip((target_speed - states[step, :, 3]) / cfg["dt"],
            cfg["amin"], cfg["amax"])
        steering = np.where(states[step, :, 3] > .02, curvature, 0.)
        desired = np.stack([acceleration, steering], axis=-1)
        controls[step] = np.clip(desired,
            controls[step - 1] - rates, controls[step - 1] + rates)
        states[step + 1] = move_batch(
            states[step], controls[step], cfg["dt"], cfg["vmax"])
    view.safety.prepare(view.belief, view.map)
    margins = view.safety.adjusted(states, view.tick)
    eligible, vectors, details = [], {}, {}
    for index, (target_speed, moving_ticks, target_curvature) in enumerate(parameters):
        stopped = np.flatnonzero(
            (np.arange(intervals + 1) > moving_ticks) &
            (states[:, index, 3] <= 1e-9))
        if not len(stopped):
            continue
        length = int(stopped[0]) + int(dwell_ticks)
        if not 3 <= length <= intervals:
            continue
        observed = min(length + 1, ConditionalReturnPlan.window + 2)
        value = margins[:length + 1, index]
        if (not np.isfinite(value).all() or value[:, 0].min() < -1e-6 or
                value[:observed].min() < -1e-6):
            continue
        assert states[length, index, 3] <= 1e-9
        sampled = controls[np.linspace(1, length - 1, 10, dtype=int), index] / [3., .65]
        endpoint = np.r_[(states[length, index, :2] - view.ego[:2]) / 3.,
            np.sin(states[length, index, 2]), np.cos(states[length, index, 2])]
        vectors[index] = np.r_[sampled.ravel(), endpoint]
        eligible.append(index)
        details[index] = dict(
            cruise_speed=float(target_speed), moving_ticks=int(moving_ticks),
            target_curvature=float(target_curvature), dwell_ticks=dwell_ticks,
            execution_horizon=length - 1,
            static_margin=float(value[:, 0].min()),
            initial_dynamic_margin=float(value[:observed, 1].min()),
            full_dynamic_margin=float(value[:, 1].min()),
            full_dynamic_stopped_tail_valid=bool(value.min() >= -1e-6),
            stopped_speed=float(states[length, index, 3]))
    selected = []
    if eligible:
        first = min(eligible, key=lambda j: (
            not details[j]["full_dynamic_stopped_tail_valid"],
            details[j]["moving_ticks"], abs(details[j]["target_curvature"]),
            details[j]["cruise_speed"]))
        selected.append(first)
        while len(selected) < min(maximum, len(eligible)):
            remaining = [j for j in eligible if j not in selected]
            chosen = max(remaining, key=lambda j: min(
                np.linalg.norm(vectors[j] - vectors[k]) for k in selected))
            selected.append(chosen)
    proposals = []
    for index in selected:
        length = details[index]["execution_horizon"] + 1
        commands = controls[:length, index]
        path = prediction(view.ego, commands, cfg)
        assert np.max(abs(path - states[:length + 1, index])) < 1e-8
        plan = OcclusionYieldPlan(
            view.tick, path, commands, "occlusion_yield", str(parameters[index]))
        plan.execution_horizon = length - 1
        plan.full_dynamic_stopped_tail_valid = details[index]["full_dynamic_stopped_tail_valid"]
        plan.yield_detail = details[index]
        check, _, _ = plan.verify(
            view.safety, view.ego, view.current, view.belief)
        assert check["valid"], check
        proposals.append(dict(index=-2000 - index, plan=plan,
            check=check, parameters=details[index]))
    contact_escape_candidates = []
    contact_escape_extremes = []
    pre_detection_active = bool(
        getattr(view, "contact_risk_pre_detection", False) and
        not bool(getattr(view.belief, "detected_ever", False)))
    if (getattr(view, "contact_risk_gate", False) and
            pre_detection_active and
            len(eligible) >= 2):
        # Keep the ordinary yield bank unchanged.  Expose only a few
        # terminal-heading extremes as raw paths; the adviser materializes
        # and independently verifies them only after the default is predicted
        # to be contact-dominated.
        ordered = sorted(eligible, key=lambda j: float(states[
            details[j]["execution_horizon"] + 1, j, 2]))
        positions = np.rint(np.linspace(0, len(ordered) - 1, 5)).astype(int)
        contact_escape_extremes = [int(ordered[position]) for position in positions]
        for index in contact_escape_extremes:
            if index in selected:
                continue
            length = details[index]["execution_horizon"] + 1
            commands = controls[:length, index].copy()
            path = prediction(view.ego, commands, cfg)
            contact_escape_candidates.append(dict(
                index=-4000 - int(index), path=path, controls=commands,
                parameters=details[index]))
    detail = dict(
        generated=count, initially_executable=len(eligible),
        selected=[p["index"] for p in proposals],
        generation_ms=1000 * (perf_counter() - began),
        observation_window=ConditionalReturnPlan.window,
        full_static_stopped_tails=True,
        dynamic_tail_is_not_always_certified=True,
        geometric_reference_rejoin_required=False,
        contact_escape_extremes=contact_escape_extremes,
        _contact_escape_candidates=contact_escape_candidates,
        hidden_truth_used=False, persistent_certified=False)
    return proposals, detail
