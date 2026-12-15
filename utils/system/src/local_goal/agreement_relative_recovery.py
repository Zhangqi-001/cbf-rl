"""Experimental paired ensemble agreement for equal-window observed recovery.

Only an already checked alternative with at least the actual default's window
can enter this route. More than half of the outcome models must predict both
higher success and lower contact for that same alternative. The score uses
the median of the original per-model relative utilities. The production
parent still owns queue compatibility, fresh safety checks and dispatch.
"""

import ast

import numpy as np

from . import prepared_default_window as prepared
from .parallel_contract_adviser import score_default as frozen_score_default


def agreement_choice(probability, candidates, default_window, threshold):
    probability = np.asarray(probability)
    assert probability.ndim == 3 and probability.shape[1] == len(candidates) + 1
    if len(probability) < 3:
        return None
    delta = probability - probability[:, :1]
    utilities = delta[..., 0] - 5. * np.maximum(delta[..., 1], 0.)
    medians = np.median(utilities, axis=0)
    votes = (delta[..., 0] > 0.) & (delta[..., 1] < 0.)
    eligible = []
    from .observed_goal_program import ObservedGoalProgram
    for index, candidate in enumerate(candidates, 1):
        plan = candidate["plan"]
        horizon = getattr(plan, "execution_horizon", len(plan.controls) - 1)
        checked = candidate.get("check", {}).get("valid", False)
        if (not isinstance(plan, ObservedGoalProgram) and checked
                and horizon >= default_window
                and int(votes[:, index].sum()) > len(probability) // 2
                and medians[index] >= threshold):
            eligible.append(index)
    if not eligible:
        return None
    choice = max(eligible, key=lambda index: (medians[index], -index))
    return dict(
        choice=choice, option=int(candidates[choice - 1]["index"]),
        median_relative_utility=float(medians[choice]),
        per_model_relative_utility=utilities[:, choice].tolist(),
        paired_dominance_votes=int(votes[:, choice].sum()),
        ensemble_members=len(probability), original_threshold=float(threshold),
        default_window=int(default_window),
        candidate_window=int(getattr(
            candidates[choice - 1]["plan"], "execution_horizon",
            len(candidates[choice - 1]["plan"].controls) - 1)))


def score_default(public, selector, state, candidates, default, forced=None, kind="prefix"):
    eligible = bool(
        kind == "conditional_return" and selector is not None and forced is None
        and getattr(public.belief, "detected_ever", False)
        and getattr(public, "contract_version_override", 0.) >= 53.
        and default.get("plan") is not None and candidates)
    if not eligible:
        return frozen_score_default(
            public, selector, state, candidates, default, forced, kind)
    from . import paired_contract_outcome as outcomes
    original, captured = outcomes.relative_scores, []

    def collect(probability, *args, **kwargs):
        captured.append(probability.detach().cpu().numpy())
        return original(probability, *args, **kwargs)

    outcomes.relative_scores = collect
    try:
        scored = frozen_score_default(
            public, selector, state, candidates, default, forced, kind)
    finally:
        outcomes.relative_scores = original
    if not captured:
        return scored
    required = len(default["plan"].controls) - 1
    decision = agreement_choice(
        captured[-1], candidates, required, selector.threshold)
    if decision is None:
        return scored
    choice = decision["choice"]
    selected = candidates[choice - 1]
    scored["selection"].update(
        original_ensemble_choice=int(scored["choice"]),
        agreement_relative_recovery=decision,
        selected=choice, online_truth_or_case_id_used=False,
        paired_agreement_is_advisory=True)
    scored.update(choice=choice, plan=selected["plan"], option=selected["index"])
    return scored


def agreed_selection(scored):
    decision = scored.get("selection", {}).get("agreement_relative_recovery")
    return bool(
        decision is not None and scored.get("choice") == decision["choice"]
        and scored.get("option") == decision["option"])


def transform(function):
    changed = []

    class KeepAgreedPair(ast.NodeTransformer):
        def visit_If(self, node):
            if (any(isinstance(item, ast.Name)
                    and item.id == "OBSERVED_DEFAULT_SUCCESS_FLOOR"
                    for item in ast.walk(node.test))
                    and "final_probabilities" in ast.unparse(node.test)):
                node.test = ast.BoolOp(
                    op=ast.And(), values=[
                        node.test, ast.parse(
                            "not _agreed_relative_selection(scored)",
                            mode="eval").body])
                changed.append("observed_default_retention")
            return self.generic_visit(node)

    function = KeepAgreedPair().visit(function)
    assert changed == ["observed_default_retention"], changed
    return function


def worker(*args, **kwargs):
    return prepared.transformed_worker(
        transform=transform,
        bindings={"score_default": score_default,
                  "_agreed_relative_selection": agreed_selection})(*args, **kwargs)


def node_budget_worker(*args, **kwargs):
    from . import nonholonomic_task_path
    from .isolated_clock_replay import zero_wrapper_clock
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    return worker(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as module, isolated_clock_replay as clocks
    module.adviser_worker = (
        node_budget_worker if module.adviser_worker is clocks.node_budget_adviser_worker
        else worker)
