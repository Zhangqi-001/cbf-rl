"""Opt-in prepared branches around the preserved complete controller."""

from functools import wraps
from time import perf_counter

import numpy as np

from .observation_contingency import (
    ContingentGoalProgram, choose, prepare, public_view, queue_current)


def install(task_continuation=False, selective_continuation=False):
    from .joint_observed_reserve import JointObservedReserveEnv

    prepare_branch, choose_branch = prepare, choose
    assert not (task_continuation and selective_continuation)
    if selective_continuation:
        from .selective_continuation import prepare as prepare_branch
        from .selective_continuation import choose as choose_branch
    elif task_continuation:
        from .task_continuation import prepare as prepare_branch
        from .task_continuation import choose as choose_branch
    original = JointObservedReserveEnv.decide

    @wraps(original)
    def decide(env, observation):
        began = perf_counter()
        sensor_ms = env.observe_ms
        current = queue_current(env)
        library = getattr(env, "_observation_branch_library", None)
        diagnostic = dict(
            enabled=True, selected=False, branch_search_after_failure=False,
            hidden_truth_used=False, dispatch_budget_ms=80.,
            acceptance_cutoff_ms=65., communication_ms=0.,
            in_process_preparation=True, task_continuation=task_continuation,
            selective_continuation=selective_continuation)
        plan = None
        saved = None
        if library is not None and current is not None:
            ready_ms = max(
                0., (library["causal_ready_s"] - env.tick * env.cfg["dt"]) * 1000)
            diagnostic["prepared_result_ready_ms"] = ready_ms
            if ready_ms <= 65.:
                env.safety.prepare(env.belief, env.map)
                main = library["main"]
                if selective_continuation:
                    main = (env.prefix_plan
                            if env.tick < env.prefix_until else None)
                    diagnostic["prepared_main_is_current"] = main is library["main"]
                    diagnostic["current_main"] = (
                        None if main is None else dict(
                            source=main.source, tick=main.tick, end_tick=main.end_tick))
                plan, checked = choose_branch(
                    library["branches"], main, env.safety,
                    env.ego, current, env.belief)
                diagnostic["selection"] = checked
                elapsed_ms = sensor_ms + 1000 * (perf_counter() - began)
                if max(elapsed_ms, ready_ms) > 65.:
                    plan = None
                    diagnostic["selection_deadline_rejected"] = True
            else:
                diagnostic["preparation_not_ready_by_cutoff"] = True
        if plan is not None and getattr(env, "reserve_task_policy", False):
            names = ("prefix_plan", "prefix_start", "prefix_until",
                     "contract_until", "online_next", "online_reference")
            saved = {name: getattr(env, name, None) for name in names}
            env.set_prefix(plan, plan.execution_horizon)
            env.contract_until = env.prefix_until
            diagnostic["selected"] = True
        active = isinstance(env.prefix_plan, ContingentGoalProgram)
        flags = None
        if active:
            # Keep the independently checked program's inputs until the next
            # received observation; the original prefix verifier still runs.
            flags = (env.rolling_detected, env.online_event_driven, env.online_next)
            env.rolling_detected = env.online_event_driven = False
            env.online_next = max(env.online_next, env.tick + 1)
        prework_ms = 1000 * (perf_counter() - began)
        diagnostic["selection_and_queue_ms"] = prework_ms
        env.observe_ms = sensor_ms + prework_ms
        try:
            control, timing = original(env, observation)
        finally:
            env.observe_ms = sensor_ms
            if flags is not None:
                env.rolling_detected, env.online_event_driven = flags[:2]
                # A fresh fallback's next-query schedule remains authoritative.
                if isinstance(env.prefix_plan, ContingentGoalProgram):
                    env.online_next = flags[2]
        used = bool(
            isinstance(env.prefix_plan, ContingentGoalProgram)
            and timing.get("continuous_prefix", {}).get("used")
            and not timing["executor_deadline_miss"])
        diagnostic["branch_input_scheduled"] = used
        if saved is not None and not used and env.prefix_plan is plan:
            for name, value in saved.items():
                setattr(env, name, value)
            diagnostic["rejected_activation_rolled_back"] = True
        if used:
            env.scheduled["meta"].update(
                contingency_prepared_tick=env.prefix_plan.completion_witness.get(
                    "prepared_source_tick"),
                contingency_activated_tick=env.prefix_plan.tick)
            timing["scheduled_meta"] = env.scheduled["meta"]
            diagnostic["active_program_tick"] = env.prefix_plan.tick
            diagnostic["active_checked_until"] = env.prefix_plan.checked_until
        # Preparation follows the actual default/adviser scheduling service.
        # It is fully charged and must fit before the unchanged 65 ms cutoff.
        old_chain = max(
            timing["complete_chain_ms"],
            timing.get("complete_chain_with_adviser_ms", 0.))
        wall = sensor_ms + 1000 * (perf_counter() - began)
        preparation_start_ms = max(old_chain, wall)
        budget_ms = min(35., 65. - preparation_start_ms - .5)
        main = env.prefix_plan
        branch_candidates = []
        if (budget_ms >= 5. and main is not None
                and timing.get("continuous_prefix", {}).get("used")
                and not timing["executor_deadline_miss"]
                and env.online_reference is not None):
            start = perf_counter()
            public = public_view(env)
            remaining = budget_ms - 1000 * (perf_counter() - start)
            branch_candidates, preparation = prepare_branch(
                public, main, max(0., remaining))
            preparation["public_packet_ms"] = 1000 * (
                perf_counter() - start) - preparation["generation_ms"]
            done_ms = preparation_start_ms + 1000 * (perf_counter() - start)
            diagnostic["preparation"] = preparation
            diagnostic["preparation_done_ms"] = done_ms
            if done_ms <= 65.:
                env._observation_branch_library = dict(
                    main=main, branches=branch_candidates,
                    source_tick=env.tick,
                    causal_ready_s=env.tick * env.cfg["dt"] + done_ms / 1000)
            else:
                diagnostic["preparation_cutoff_rejected"] = True
                env._observation_branch_library = None
            timing["complete_chain_ms"] = max(old_chain, done_ms)
            timing["complete_chain_with_adviser_ms"] = max(old_chain, done_ms)
        else:
            diagnostic["preparation_skipped"] = (
                "no_remaining_cutoff_budget" if budget_ms < 5.
                else "no_checked_selected_main")
            # An earlier bank can survive a skipped preparation only while
            # its common physical prefix still matches at activation.
            timing["complete_chain_ms"] = max(old_chain, wall)
            timing["complete_chain_with_adviser_ms"] = max(old_chain, wall)
        diagnostic["complete_service_ms"] = timing["complete_chain_ms"]
        timing["observation_contingency"] = diagnostic
        return control, timing

    JointObservedReserveEnv.decide = decide
