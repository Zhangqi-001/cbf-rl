"""Prepare one complete detour before reading the authoritative default."""

from time import perf_counter

from scipy.stats import qmc

from .continuous_completion_bank import propose
from .prepared_default_window import (
    GOAL_KINDS, prepare_bank as original_prepare,
    request_signature, select_bank as original_select, transformed_worker)


def prepare_bank(public, packet, kind, maximum, speed_cap):
    from .observed_goal_program import ObservedGoalProgram
    from .parallel_contract_adviser import candidate_inputs

    if (kind not in GOAL_KINDS or not public.belief.detected_ever
            or getattr(public, "goal_program_force_prefix_fallback", False)):
        return original_prepare(public, packet, kind, maximum, speed_cap)
    began = perf_counter()
    signature = request_signature(public)
    ObservedGoalProgram.window = 25
    goal_state, goals, goal_bank = candidate_inputs(
        public, packet.get("horizon", 10), "observed_goal_program", maximum, speed_cap)
    if goals:
        return original_prepare(public, packet, kind, maximum, speed_cap)
    budget = min(50., max(0., 55. - 1000 * (perf_counter() - began)))
    program, generation = propose(public, 25, budget_ms=budget)
    assert request_signature(public) == signature
    return dict(
        signature=signature, window=25,
        parameters=(packet.get("horizon", 10), kind, maximum, speed_cap),
        program=program, generation=generation, goal_bank=goal_bank,
        precompute_ms=1000 * (perf_counter() - began),
        continuous_completion_attempted=True)


def select_bank(public, packet, kind, maximum, speed_cap, prepared, default):
    from .default_window_generation import annotate_candidates

    if not prepared or not prepared.get("continuous_completion_attempted", False):
        return original_select(
            public, packet, kind, maximum, speed_cap, prepared, default)
    window = max(10, len(default["plan"].controls) - 1)
    parameters = (packet.get("horizon", 10), kind, maximum, speed_cap)
    reuse = bool(
        prepared["window"] == window and prepared["parameters"] == parameters
        and prepared["signature"] == request_signature(public))
    program = prepared["program"] if reuse else None
    if program is None:
        state, candidates, bank = original_select(
            public, packet, kind, maximum, speed_cap, None, default)
    else:
        witness = program.completion_witness
        index = witness["prefix_candidate_index"]
        candidates = [dict(index=index, plan=program)]
        state = None
        bank = dict(
            total=1, valid=1, selected=[index],
            goal_program=witness, advice_kind="observed_goal_program",
            ordinary_goal_search=prepared["goal_bank"],
            continuous_complete_task_witness=True, hidden_truth_used=False)
        annotate_candidates(candidates, bank, window)
    bank["continuous_completion_generation"] = dict(
        prepared["generation"], exact_request_and_window_reused=reuse,
        actual_following_intervals=window,
        precompute_ms=prepared["precompute_ms"],
        online_selection_uses_counterfactual_outcomes=False)
    return state, candidates, bank


def worker(*args, **kwargs):
    # Load the Sobol direction table during the normal worker startup.
    qmc.Sobol(12, scramble=False).random_base2(9)
    return transformed_worker(bindings={
        "_prepare_window_bank": prepare_bank,
        "_select_window_bank": select_bank,
    })(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as adviser
    from .verified_handoff_execution import install as install_execution

    install_execution()
    adviser.adviser_worker = worker
