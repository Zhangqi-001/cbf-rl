"""Require the goal program's current static completion witness after rebase.

This adds a task-completion check to an unchanged dynamic observation window.
A rejected witness follows ObservedGoalProgram's existing moving-renewal path.
"""

from collections import Counter
from functools import wraps

import numpy as np

from src.stage3e.execution import prediction


COUNTS = Counter()


def current_witness(plan, safety, state, belief):
    index = int(belief.tick) - plan.tick
    controls = plan.controls[index:]
    path = prediction(state, controls, safety.cfg)
    static = safety.static_margin(path[:, :2])
    static -= path[:, 3].max() * safety.cfg["dt"] / 2.
    distances = np.linalg.norm(path[:, :2] - safety.goal, axis=1)
    reaches = (distances <= safety.cfg["goal_radius"]) & (path[:, 3] <= .25)
    time_ok = len(controls) <= safety.cfg["max_steps"] - belief.tick
    passed = bool(np.isfinite(static).all() and static.min() >= -1e-6
                  and reaches.any() and distances[-1] <= safety.cfg["goal_radius"]
                  and time_ok)
    return dict(
        valid=passed, actual_state_static_completion_checked=True,
        static_margin=float(static.min()), terminal_distance=float(distances[-1]),
        goal_step=int(reaches.argmax()) if reaches.any() else None,
        remaining_controls=len(controls), fits_original_task_horizon=bool(time_ok),
        current_observation_window_unchanged=True,
        dynamic_certificate=False, persistent_certified=False,
        hidden_truth_used=False)


def install():
    from .conditional_return import ConditionalReturnPlan
    from .observed_goal_program import ObservedGoalProgram
    from . import metadrive_contract_task

    previous = ConditionalReturnPlan.verify

    @wraps(previous)
    def verify(plan, safety, state, current, belief):
        detail, path, inputs = previous(plan, safety, state, current, belief)
        task = metadrive_contract_task.ACTIVE
        if (not isinstance(plan, ObservedGoalProgram) or task is None
                or belief is not task.controller.belief or not detail["valid"]):
            return detail, path, inputs
        COUNTS["current_completion_witness_checks"] += 1
        witness = current_witness(plan, safety, state, belief)
        if not witness["valid"]:
            COUNTS["lost_completion_witnesses"] += 1
            detail = dict(detail, valid=False,
                          reason="current_static_completion_witness_lost")
            path, inputs = None, None
        detail["current_static_completion"] = witness
        return detail, path, inputs

    ConditionalReturnPlan.verify = verify
