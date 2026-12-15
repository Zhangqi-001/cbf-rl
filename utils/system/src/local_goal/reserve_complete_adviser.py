"""Replace a declining complete window with a checked longer maneuver."""

from functools import partial
from time import perf_counter

from scipy.stats import qmc

from . import continuous_completion_bank as completion
from .continuous_handoff_bank import generate
from .deadline_complete_adviser import (
    prepare_bank as ordinary_prepare, select_bank as ordinary_select)
from .default_window_generation import annotate_candidates, required_window
from .observed_goal_program import ObservedGoalProgram
from .prepared_default_window import GOAL_KINDS, request_signature, transformed_worker
from .queued_complete_adviser import select as queued_select


def prepare(public, packet, kind, maximum, speed_cap):
    if (kind not in GOAL_KINDS or not public.belief.detected_ever
            or not isinstance(public.prefix_plan, ObservedGoalProgram)
            or getattr(public, "goal_program_force_prefix_fallback", False)):
        return ordinary_prepare(
            public, packet, kind, maximum, speed_cap, continuous_precompute=False)
    began = perf_counter()
    signature = request_signature(public)
    previous = completion.generate
    try:
        completion.generate = partial(
            generate, successor_subset=True, feedback_turn_basis=True)
        program, detail = completion.propose(public, 46, budget_ms=50.)
    finally:
        completion.generate = previous
    prepared = None
    if program is None and (perf_counter() - began) * 1000 < 43.:
        prepared = ordinary_prepare(
            public, packet, kind, maximum, speed_cap, continuous_precompute=False)
    prepared = prepared or dict(
        signature=signature, window=46,
        parameters=(packet.get("horizon", 10), kind, maximum, speed_cap))
    assert request_signature(public) == signature
    prepared.update(
        prepared_began=began,
        long_reserve_attempted=True, long_program=program, long_generation=detail,
        precompute_ms=(perf_counter() - began) * 1000,
        long_search_before_ordinary=True)
    return prepared


def select(public, packet, kind, maximum, speed_cap, prepared, default):
    if not prepared or not prepared.get("long_reserve_attempted"):
        return queued_select(
            public, packet, kind, maximum, speed_cap, prepared, default)
    window = required_window(public, default, kind)
    program = prepared["long_program"]
    if program is None and prepared.get("exact_ordinary_complete_reused"):
        state, candidates, bank = ordinary_select(
            public, packet, kind, maximum, speed_cap, prepared, default)
        bank["long_complete_reserve"] = prepared["long_generation"]
        return state, candidates, bank
    candidates, witness = [], dict(found=False)
    if program is not None:
        assert program.window >= window
        witness = program.completion_witness
        candidates = [dict(index=witness["prefix_candidate_index"], plan=program)]
    bank = dict(
        total=len(candidates), valid=len(candidates),
        selected=[candidate["index"] for candidate in candidates],
        goal_program=witness, advice_kind="observed_goal_program",
        long_complete_reserve=prepared["long_generation"],
        continuing_contract_requery=True,
        actual_default_following_intervals=window,
        complete_checked_window=46 if program is not None else None,
        hidden_truth_used=False, persistent_certified=False,
        no_smaller_window_claimed_as_long_reserve=True,
        precompute_ms=prepared["precompute_ms"])
    annotate_candidates(candidates, bank, window)
    return None, candidates, bank


def worker(*args, **kwargs):
    completion.generate = partial(generate, successor_subset=True)
    qmc.Sobol(12, scramble=False).random_base2(9)
    return transformed_worker(bindings={
        "_prepare_window_bank": prepare,
        "_select_window_bank": select,
    })(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as module
    from .deadline_complete_adviser import install as install_contract
    install_contract()
    module.adviser_worker = worker
