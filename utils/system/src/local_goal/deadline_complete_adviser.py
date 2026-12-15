"""Reuse exactly matching ordinary contracts and bound complete generation."""

from copy import copy
from functools import partial
from time import perf_counter

from scipy.stats import qmc

from .continuous_completion_adviser import select_bank as previous_select
from .continuous_completion_bank import propose
from .conditional_return import ConditionalReturnPlan
from .default_window_generation import annotate_candidates, required_window
from .prepared_default_window import (
    GOAL_KINDS, prepare_bank as original_prepare,
    request_signature, transformed_worker)
from src.stage3e.execution import propagated


def next_window_checked(public, plan):
    current = (public.scheduled["control"] if public.scheduled is not None
               else public.current)
    public.safety.prepare(public.belief, public.map)
    checked, path, inputs = ConditionalReturnPlan.verify(
        plan, public.safety, public.ego, current, public.belief)
    if not checked["valid"]:
        return False
    future = propagated(public.belief, public.tick + 1)
    safety = copy(public.safety)
    safety.trees, safety.occupancy = {}, None
    safety.prepare(future, public.map)
    successor, _, _ = ConditionalReturnPlan.verify(
        plan, safety, path[1], inputs[1], future)
    plan._deadline_complete_min_margin = min(
        float(checked["full"]), float(successor["full"]))
    return bool(successor["valid"])


def select_bank(public, packet, kind, maximum, speed_cap, prepared, default):
    window = required_window(public, default, kind)
    parameters = (packet.get("horizon", 10), kind, maximum, speed_cap)
    reusable = bool(
        prepared and window is not None and prepared["window"] >= window
        and prepared["parameters"] == parameters
        and prepared["signature"] == request_signature(public))
    if reusable and prepared.get("exact_ordinary_complete_reused"):
        state, candidates, bank = prepared["result"]
    elif (reusable and prepared.get("continuous_completion_attempted")
          and prepared["program"] is not None):
        program = prepared["program"]
        candidates = [dict(
            index=program.completion_witness["prefix_candidate_index"], plan=program)]
        state = None
        bank = dict(
            total=1, valid=1, selected=[candidates[0]["index"]],
            goal_program=program.completion_witness,
            advice_kind="observed_goal_program",
            continuous_complete_task_witness=True,
            continuous_completion_generation=prepared["generation"],
            hidden_truth_used=False)
    else:
        return previous_select(
            public, packet, kind, maximum, speed_cap, prepared, default)
    annotate_candidates(candidates, bank, window)
    bank["deadline_complete_precomputation"] = dict(
        complete_checked_following_intervals=prepared["window"],
        actual_default_following_intervals=window,
        exact_request_and_queue_matched=True,
        stronger_checked_window_covers_actual=prepared["window"] >= window,
        original_margin_and_dispatch_checks_retained=True,
        precompute_ms=prepared["precompute_ms"])
    return state, candidates, bank


def prepare_bank(public, packet, kind, maximum, speed_cap,
                 continuous_precompute=True):
    from .observed_goal_program import ObservedGoalProgram
    from .parallel_contract_adviser import candidate_inputs

    if (kind not in GOAL_KINDS or not public.belief.detected_ever
            or getattr(public, "goal_program_force_prefix_fallback", False)):
        return original_prepare(public, packet, kind, maximum, speed_cap)
    began = perf_counter()
    signature = request_signature(public)
    ObservedGoalProgram.window = 25
    state, goals, bank = candidate_inputs(
        public, packet.get("horizon", 10), "observed_goal_program", maximum, speed_cap)
    if goals and not bank.get("goal_program_shadow_prefix", False):
        goals = [candidate for candidate in goals
                 if next_window_checked(public, candidate["plan"])]
        bank["valid"] = len(goals)
        bank["selected"] = [candidate["index"] for candidate in goals]
    ordinary = None
    if goals:
        if (bank.get("goal_program_shadow_prefix", False)
                or kind == "observed_goal_program_stopping"):
            return original_prepare(public, packet, kind, maximum, speed_cap)
        bank["advice_kind"] = "observed_goal_program"
        bank["preserved_prefix_fallback_allowed"] = getattr(
            public, "goal_prefix_fallback_allowed", False)
        assert request_signature(public) == signature
        ordinary = dict(
            signature=signature, window=25,
            prepared_began=began,
            parameters=(packet.get("horizon", 10), kind, maximum, speed_cap),
            result=(state, goals, bank),
            precompute_ms=(perf_counter() - began) * 1000,
            exact_ordinary_complete_reused=True)
    if not continuous_precompute:
        return ordinary or dict(
            signature=signature, window=25, prepared_began=began,
            parameters=(packet.get("horizon", 10), kind, maximum, speed_cap),
            program=None, generation=dict(reason="wait_for_actual_default"),
            precompute_ms=(perf_counter() - began) * 1000,
            continuous_completion_attempted=True)
    budget = min(50., max(0., 55. - (perf_counter() - began) * 1000))
    program, generation = propose(public, 25, budget_ms=budget)
    if program is not None and not next_window_checked(public, program):
        program = None
    if ordinary is not None:
        def rank(plan):
            return (
                -float(getattr(plan, "_deadline_complete_min_margin", float("-inf"))),
                int(plan.completion_witness.get("goal_step", len(plan.controls))))
        original_goal = min(goals, key=lambda candidate: rank(candidate["plan"]))
        choose_continuous = bool(
            program is not None and rank(program) < rank(original_goal["plan"]))
        comparison = dict(
            rule="maximum_current_next_clearance_then_complete_goal_time",
            ordinary_margin=-rank(original_goal["plan"])[0],
            ordinary_goal_steps=rank(original_goal["plan"])[1],
            continuous_found=program is not None,
            continuous_margin=None if program is None else -rank(program)[0],
            continuous_goal_steps=None if program is None else rank(program)[1],
            continuous_selected=choose_continuous,
            counterfactual_outcomes_used=False)
        if not choose_continuous:
            bank["complete_choice_comparison"] = comparison
            ordinary["precompute_ms"] = (perf_counter() - began) * 1000
            return ordinary
        generation["complete_choice_comparison"] = comparison
    assert request_signature(public) == signature
    return dict(
        signature=signature, window=25,
        parameters=(packet.get("horizon", 10), kind, maximum, speed_cap),
        program=program, generation=generation, goal_bank=bank,
        precompute_ms=(perf_counter() - began) * 1000,
        continuous_completion_attempted=True)


def worker(*args, **kwargs):
    from . import continuous_completion_bank as bank
    from .continuous_handoff_bank import generate

    bank.generate = partial(generate, successor_subset=True)
    qmc.Sobol(12, scramble=False).random_base2(9)
    return transformed_worker(bindings={
        "_prepare_window_bank": prepare_bank,
        "_select_window_bank": select_bank,
    })(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as module
    from .deadline_complete_contract import install as install_late

    install_late()
    module.adviser_worker = worker
