"""Complete the actually dispatched default before an optional new search."""

from copy import copy
from functools import partial
from time import perf_counter

from scipy.stats import qmc

from .conditional_return import ConditionalReturnPlan
from .continuous_completion_bank import propose as continuous
from .deadline_complete_adviser import (
    prepare_bank, select_bank as prepared_select)
from .default_window_generation import annotate_candidates, required_window
from .prepared_default_window import GOAL_KINDS, transformed_worker
from .queued_default_completion import propose as complete_default
from src.stage3e.execution import propagated


def dynamic_margin(public, plan, window):
    current = (public.scheduled["control"] if public.scheduled is not None
               else public.current)
    requested = plan.window
    try:
        plan.window = window
        public.safety.prepare(public.belief, public.map)
        check, path, inputs = ConditionalReturnPlan.verify(
            plan, public.safety, public.ego, current, public.belief)
        if not check["valid"]:
            return float("-inf")
        first = public.safety.adjusted(path[:, None], public.tick)[:, 0, 1].min()
        future = propagated(public.belief, public.tick + 1)
        safety = copy(public.safety)
        safety.trees, safety.occupancy = {}, None
        safety.prepare(future, public.map)
        check, following, _ = ConditionalReturnPlan.verify(
            plan, safety, path[1], inputs[1], future)
        if not check["valid"]:
            return float("-inf")
        second = safety.adjusted(following[:, None], public.tick + 1)[:, 0, 1].min()
        return float(min(first, second))
    finally:
        plan.window = requested


def select(public, packet, kind, maximum, speed_cap, prepared, default):
    if (prepared is None or "prepared_began" not in prepared or kind not in GOAL_KINDS
            or getattr(public, "goal_program_force_prefix_fallback", False)):
        return prepared_select(
            public, packet, kind, maximum, speed_cap, prepared, default)
    window = required_window(public, default, kind)
    began = prepared["prepared_began"]
    remaining = 55. - (perf_counter() - began) * 1000
    program, detail = (None, dict(
        found=False, reason="actual_default_arrived_after_generation_budget"))
    if remaining >= 4.:
        program, detail = complete_default(
            public, default["plan"], budget_ms=min(35., remaining))
    ordinary = (prepared["result"][1]
                if prepared.get("exact_ordinary_complete_reused") else [])
    best = (max(ordinary, key=lambda candidate:
                dynamic_margin(public, candidate["plan"], window))
            if ordinary else None)
    if program is not None and best is not None:
        ordinary_margin = dynamic_margin(public, best["plan"], window)
        ordinary_rank = (-ordinary_margin, best["plan"].completion_witness["goal_step"])
        queued_rank = (
            -detail["checked_dynamic_margin"], program.completion_witness["goal_step"])
        detail["ordinary_comparison"] = dict(
            rule="maximum_current_next_dynamic_margin_then_goal_time",
            ordinary_dynamic_margin=ordinary_margin,
            queued_dynamic_margin=detail["checked_dynamic_margin"],
            queued_selected=queued_rank < ordinary_rank,
            counterfactual_outcomes_used=False)
        if queued_rank >= ordinary_rank:
            program = None
    if program is None and best is not None:
        state, candidates, bank = prepared_select(
            public, packet, kind, maximum, speed_cap, prepared, default)
        bank["queued_default_completion"] = detail
        return state, candidates, bank
    fallback = None
    if program is None:
        remaining = 55. - (perf_counter() - began) * 1000 - 3.
        if remaining >= 4.:
            program, fallback = continuous(public, max(25, window), budget_ms=remaining)
    candidates = []
    witness = dict(found=False)
    if program is not None:
        witness = program.completion_witness
        candidates = [dict(index=witness["prefix_candidate_index"], plan=program)]
    bank = dict(
        total=len(candidates), valid=len(candidates),
        selected=[candidate["index"] for candidate in candidates],
        goal_program=witness, advice_kind="observed_goal_program",
        queued_default_completion=detail,
        continuous_fallback=fallback,
        generation_after_actual_default_ms=(perf_counter() - began) * 1000,
        complete_search_budget_ms=55.,
        hidden_truth_used=False,
        no_unchecked_candidate_admitted=True)
    annotate_candidates(candidates, bank, window)
    return None, candidates, bank


def worker(*args, **kwargs):
    from . import continuous_completion_bank as bank
    from .continuous_handoff_bank import generate
    bank.generate = partial(generate, successor_subset=True)
    qmc.Sobol(12, scramble=False).random_base2(9)
    return transformed_worker(bindings={
        "_prepare_window_bank": partial(prepare_bank, continuous_precompute=False),
        "_select_window_bank": select,
    })(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as module
    from .deadline_complete_adviser import install as install_contract
    install_contract()
    module.adviser_worker = worker
