"""Refine early return commands continuously, then rebuild an exact rejoin."""
from time import perf_counter

import numpy as np

from .path_braking_recourse import PrefixPlan
from .rejoining_contract_bank import candidate_bank as return_bank
from src.stage3e.execution import prediction


def candidate_bank(env, maximum=6, horizon=5, conditional=True, include_features=False,
                   speed_cap=None, diverse=False):
    assert conditional and not include_features and maximum >= 4
    began = perf_counter()
    _, retained, original = return_bank(env, 2, horizon, conditional=True,
        include_features=False, speed_cap=speed_cap, diverse=diverse)
    if len(retained) < 2:
        return None, retained, dict(original, continuous_seed_refinement=True,
            reason='fewer_than_two_rejoin_paths', generation_ms=1000 * (perf_counter() - began))
    first, second = [option['plan'].controls for option in retained]
    intervals = min(12, len(first) - 1, len(second) - 1)
    seeds = []
    # One continuous midpoint leaves time for transport and the independent
    # executor check; its rejoin still has multiple speeds and lookaheads.
    for alpha in [.5]:
        controls = (1. - alpha) * first[:intervals + 1] + alpha * second[:intervals + 1]
        rate_bound = ((1. - alpha) * abs(np.diff(first[:intervals + 1], axis=0)) +
                      alpha * abs(np.diff(second[:intervals + 1], axis=0)))
        assert (abs(np.diff(controls, axis=0)) <= rate_bound + 1e-10).all()
        current = env.scheduled['control'] if env.scheduled is not None else env.current
        assert abs(controls[0] - current).max() < 1e-8
        path = prediction(env.ego, controls, env.cfg)
        seed_id = 2000 + int(alpha * 100)
        seed = PrefixPlan(env.tick, path, controls, 'continuous_return_seed', str(seed_id))
        seeds.append(dict(index=seed_id, plan=seed))
    _, refined, detail = return_bank(env, 12, intervals, conditional=True,
        include_features=False, speed_cap=speed_cap, seeds_override=seeds)
    selected = list(retained)
    used = set()
    added = set()
    # Cover the continuous seed values before filling the remaining slot with
    # another independently checked rejoin, preserving both original choices.
    for distinct in [True, False]:
        for option in refined:
            if option['index'] in added:
                continue
            seed_id = option['plan'].rejoin_detail['seed_index']
            if distinct and seed_id in used:
                continue
            added.add(option['index'])
            option = dict(option, index=10000 + option['index'])
            option['plan'].rejoin_detail.update(continuous_blend_alpha=(seed_id - 2000) / 100.,
                continuous_seed_intervals=intervals)
            selected.append(option)
            used.add(seed_id)
            if len(selected) >= maximum:
                break
        if len(selected) >= maximum:
            break
    return None, selected, dict(original, selected=[option['index'] for option in selected],
        original_return_bank=original, continuous_seed_refinement=True,
        blend_alphas=[.5], blended_intervals=intervals,
        refined_bank=detail, generation_ms=1000 * (perf_counter() - began),
        original_first_two_retained=True, hidden_truth_used=False,
        persistent_certified=False)
