"""One full-window value decision, followed by the unchanged teacher policy."""

import ast
from copy import deepcopy
from time import perf_counter

import numpy as np

from .corrected_observed_value import Selector as CorrectedSelector
from .corrected_observed_value import transform_worker as corrected_transform
from .paired_contract_outcome import Selector as FrozenSelector
from .prepared_default_window import (
    GOAL_KINDS, prepare_bank as original_prepare, request_signature,
    select_bank as original_select, transformed_worker)


class Selector(CorrectedSelector):
    def choose(self, state, descriptors):
        if (self.env is not None
                and getattr(self.env, "_full_window_contract_consumed", False)):
            return FrozenSelector.choose(self, state, descriptors)
        return super().choose(state, descriptors)


def _candidates(public, packet, kind, maximum, speed_cap, window):
    from .full_window_prefix_bank import candidate_bank
    from .observed_goal_program import ObservedGoalProgram
    from .parallel_contract_adviser import candidate_inputs

    ObservedGoalProgram.window = window
    state, candidates, bank = candidate_inputs(
        public, packet.get("horizon", 10), kind, maximum, speed_cap)
    if bank.get("advice_kind", kind) != "observed_prefix_fast":
        return state, candidates, bank
    _, replacements, full = candidate_bank(public, maximum, window)
    original_valid = bank.get("valid")
    # Keep the original scheduling telemetry, including its short-bank
    # valid-count. The new full-window bank is declared separately.
    full_public = {key: value for key, value in full.items() if not key.startswith("_")}
    bank.update(
        selected=[candidate["index"] for candidate in replacements],
        full_window_candidate_bank=full_public,
        full_default_window_prefix=True,
        actual_following_intervals=window,
        no_shortening_of_default_window=True,
        legacy_scheduler_bank_valid_preserved=True,
        legacy_scheduler_bank_valid=original_valid,
        contact_escape_extremes=full.get("contact_escape_extremes", []),
        _contact_escape_candidates=[], _contact_escape_paths=None,
        _contact_escape_controls=None, _contact_escape_indices=[])
    return state, replacements, bank


def prepare_bank(public, packet, kind, maximum, speed_cap):
    if not getattr(public, "_full_window_learning_active", False) or kind not in GOAL_KINDS:
        return original_prepare(public, packet, kind, maximum, speed_cap)
    started = perf_counter()
    signature = request_signature(public)
    result = _candidates(public, packet, kind, maximum, speed_cap, 25)
    assert request_signature(public) == signature
    return dict(
        signature=signature, window=25, result=result,
        parameters=(packet.get("horizon", 10), kind, maximum, speed_cap),
        precompute_ms=1000 * (perf_counter() - started),
        full_window_bank_precomputed=True)


def select_bank(public, packet, kind, maximum, speed_cap, prepared, default):
    if not getattr(public, "_full_window_learning_active", False) or kind not in GOAL_KINDS:
        return original_select(public, packet, kind, maximum, speed_cap, prepared, default)
    from .default_window_generation import annotate_candidates
    started = perf_counter()
    window = max(10, len(default["plan"].controls) - 1)
    assert window <= 46
    parameters = (packet.get("horizon", 10), kind, maximum, speed_cap)
    reuse = bool(
        prepared is not None and prepared["window"] == window
        and prepared["parameters"] == parameters
        and prepared["signature"] == request_signature(public)
        and prepared.get("full_window_bank_precomputed", False))
    state, candidates, bank = (
        prepared["result"] if reuse
        else _candidates(public, packet, kind, maximum, speed_cap, window))
    annotate_candidates(candidates, bank, window)
    bank["prepared_default_window_bank"] = dict(
        anticipated_following_intervals=25,
        actual_following_intervals=window, exact_request_bank_reused=reuse,
        precompute_ms=0. if prepared is None else prepared["precompute_ms"],
        post_default_generation_ms=1000 * (perf_counter() - started),
        same_received_belief_only=True, original_candidate_checks_retained=True,
        original_long_admission_check_retained=True,
        different_window_recomputed=prepared is not None and not reuse)
    return state, candidates, bank


def transform(function):
    function = corrected_transform(function)
    loop = next(
        node for node in next(node for node in function.body if isinstance(node, ast.Try)).body
        if isinstance(node, ast.While))
    apply = next(
        index for index, node in enumerate(loop.body)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "apply_packet")
    loop.body[apply + 1:apply + 1] = ast.parse(
        "public._full_window_learning_active = bool(\n"
        "    selector is not None and selector.config.get('full_window_once', False)\n"
        "    and public.belief.detected_ever\n"
        "    and not getattr(public, '_full_window_contract_consumed', False))\n"
        "if selector is not None:\n"
        "    selector.config['corrected_observed_default_recovery'] = public._full_window_learning_active\n"
        "    selector.config['corrected_observed_relative_admission'] = public._full_window_learning_active\n"
    ).body
    send = next(
        index for index, node in enumerate(loop.body)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "connection.send_bytes")
    loop.body[send:send] = ast.parse(
        "if (getattr(public, '_full_window_learning_active', False)\n"
        "        and bank.get('full_default_window_prefix', False)\n"
        "        and candidates):\n"
        "    scored['selection'].update(\n"
        "        full_window_once_value_decision=True,\n"
        "        after_this_decision_use_unchanged_teacher=True,\n"
        "        no_rule_branch_admission_exemption=True)\n"
    ).body
    return function


def worker(*args, **kwargs):
    return transformed_worker(
        transform=transform,
        bindings={"Selector": Selector, "_prepare_window_bank": prepare_bank,
                  "_select_window_bank": select_bank})(*args, **kwargs)


def node_budget_worker(*args, **kwargs):
    from . import nonholonomic_task_path
    from .isolated_clock_replay import zero_wrapper_clock
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    return worker(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as adviser, isolated_clock_replay as clocks
    from .joint_observed_reserve import JointObservedReserveEnv

    original_packet = adviser.dynamic_packet

    def packet(env):
        result = original_packet(env)
        result["fields"]["_full_window_contract_consumed"] = bool(
            getattr(env, "_full_window_contract_consumed", False))
        return result

    original_finish = JointObservedReserveEnv.finish_observed_advice

    def finish(env, control, timing, *args, **kwargs):
        result = original_finish(env, control, timing, *args, **kwargs)
        event = timing.get("critical_contract") or {}
        if event.get("selection", {}).get("full_window_once_value_decision", False):
            env._full_window_contract_consumed = True
            event["full_window_value_contract_complete"] = dict(
                decision_tick=env.tick, admitted=event.get(
                    "execution_admission", {}).get("first_command_scheduled", False),
                later_policy="unchanged_prepared_window_teacher",
                original_safety_and_dispatch_checks_retained=True)
        return result

    adviser.dynamic_packet = packet
    JointObservedReserveEnv.finish_observed_advice = finish
    adviser.adviser_worker = (
        node_budget_worker if adviser.adviser_worker is clocks.node_budget_adviser_worker
        else worker)
