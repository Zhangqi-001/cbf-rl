"""Exact moving contracts that include a checked return to the task reference.

A sampled turn is followed by concrete rate-limited tracking commands. The
handoff occurs after that return, rather than after an arbitrary short prefix.
The known-belief tube is checked over the entire proposed execution contract.
"""
from types import SimpleNamespace
from copy import deepcopy

import numpy as np

from .fast_contract_bank import candidate_bank as seed_bank
from .mobile_admission import lawful_view
from .path_tracking_native import rollout
from .path_braking_recourse import PrefixPlan
from .recourse_option_data import descriptor
from src.stage3e.execution import propagated, prediction


def alignment(states, reference, arc):
    distance = np.linalg.norm(states[:, None, :2] - reference[None, :, :2], axis=-1)
    angle = (states[:, None, 2] - reference[None, :, 2] + np.pi) % (2 * np.pi) - np.pi
    nearest = (distance + .25 * (1 - np.cos(angle))).argmin(1)
    ids = np.arange(len(states))
    return distance[ids, nearest], np.abs(angle[ids, nearest]), arc[nearest]


def negative_observation_probe(env, path):
    """A hypothetical sensor branch, never a complete execution certificate."""
    belief = propagated(env.belief, env.tick)
    safety = deepcopy(env.safety, {id(env.map):env.map, id(env.graph):env.graph,
        id(env.navigator):env.navigator})
    minimum, updates = np.inf, []
    for offset in range(len(path) - 1):
        if offset:
            belief.transition(env.tick + offset)
            update = belief.observe(path[offset, :2], None)
            if update['removed']:
                updates.append(dict(offset=offset, removed=update['removed'],
                    remaining=update['new_count'], memory=update['memory_count']))
        safety.prepare(belief, env.map)
        margin = safety.adjusted(path[offset:offset + 2, None], belief.tick)[:, 0, 1]
        minimum = min(minimum, float(margin.min()))
        if minimum < -1e-6:
            break
    return dict(valid_under_all_negative_observations=minimum >= -1e-6,
        minimum_dynamic_margin=minimum, intervals_checked=offset + 1,
        required_intervals=len(path) - 1, negative_updates=updates,
        final_support=len(belief.active), final_memory=len(belief.memory),
        conditional_on_no_detection=True, positive_detection_branches_covered=False,
        execution_certificate=False, future_truth_used=False)


def candidate_bank(env, maximum=6, horizon=10, information_probe=False, conditional=False,
                   include_features=True, speed_cap=None,seeds_override=None,diverse=False):
    if seeds_override is None:
        state, seeds, seed_detail = seed_bank(env, 6, horizon, include_features=include_features)
    else:
        assert not include_features and conditional
        state,seeds=None,list(seeds_override)
        seed_detail=dict(total=len(seeds),valid=len(seeds),
            selected=[s['index'] for s in seeds],current_queue_regenerated_seeds=True,
            hidden_truth_used=False)
    # Keep lazy side-bank arrays local until the ordinary return bank has been
    # checked.  Most pre-detection queries have ample static margin and should
    # not pay the path-copy/serialization cost at all.
    contact_escape_candidates = []
    contact_escape_paths = None
    contact_escape_controls = None
    contact_escape_indices = []
    contact_escape_extremes = list(seed_detail.get(
        'contact_escape_extremes', []) or [])
    reference = np.asarray(env.online_reference)
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    _, _, origin_arc = alignment(env.ego[None], reference, arc)
    current = env.scheduled['control'] if env.scheduled is not None else env.current
    view = lawful_view(env, env.ego, current, env.belief)
    if speed_cap is not None:
        unavoidable_speed = max(float(view.ego[3]), max((float(s['plan'].path[1, 3]) for s in seeds), default=0.))
        limit = max(float(speed_cap), unavoidable_speed) + .05
        seeds = [s for s in seeds if s['plan'].path[:, 3].max() <= limit]
    pairs = [(speed, lookahead, -1) for speed in [1., 1.5, 2.]
             if speed <= env.cfg['vmax'] and (speed_cap is None or speed <= speed_cap)
             for lookahead in [.8, 1.2]]
    assert pairs
    candidates = []
    for seed in seeds:
        plan = seed['plan']
        bridge_view = SimpleNamespace(cfg=view.cfg, ego=plan.path[-1], current=plan.controls[-1],
            safety=SimpleNamespace(steps=46, goal=view.safety.goal))
        _, _, seed_arc = alignment(plan.path[-1:], reference, arc)
        for forward_join in [0., 2.5, 5.]:
            join_arc = max(float(seed_arc[0]), float(origin_arc[0]) + forward_join)
            join_index = min(int(np.searchsorted(arc, join_arc)), len(reference) - 2)
            bridge_states, bridge_controls = rollout(bridge_view, reference[join_index:], pairs)
            selected = set()
            for bridge_ticks in [15, 25, 35]:
                full_horizon = len(plan.controls) + bridge_ticks - 1
                if full_horizon > 46:
                    continue
                distance, angle, endpoint_arc = alignment(bridge_states[bridge_ticks], reference, arc)
                eligible = ((distance <= .45) & (angle <= .4) & (endpoint_arc >= origin_arc[0] + .1))
                for index in np.flatnonzero(eligible):
                    if int(index) in selected:
                        continue
                    selected.add(int(index))
                    controls = np.r_[plan.controls, bridge_controls[:bridge_ticks, index]]
                    path = np.r_[plan.path, bridge_states[1:bridge_ticks + 1, index]]
                    assert len(path) == len(controls) + 1
                    candidates.append(dict(path=path, controls=controls, seed_index=seed['index'],
                        bridge_parameters=pairs[index], bridge_ticks=bridge_ticks,
                        forward_join_m=forward_join,
                        execution_horizon=full_horizon, rejoin_distance_m=float(distance[index]),
                        rejoin_heading_rad=float(angle[index]),
                        reference_arc_advance_m=float(endpoint_arc[index] - origin_arc[0]),
                        task_cost=float(arc[-1] - endpoint_arc[index] + distance[index] + angle[index] / env.cfg['kmax'])))
    env.safety.prepare(env.belief, env.map)
    static_valid = dynamic_valid = prefix_valid = 0
    best_static = best_dynamic = None
    if candidates:
        length = max(len(c['path']) for c in candidates)
        paths = np.stack([np.pad(c['path'], ((0, length - len(c['path'])), (0, 0)), mode='edge')
                          for c in candidates], axis=1)
        margins = env.safety.adjusted(paths, env.tick)
        valid, static_candidates = [], []
        for index, candidate in enumerate(candidates):
            value = margins[:len(candidate['path']), index]
            static_valid += bool(np.isfinite(value[:, 0]).all() and value[:, 0].min() >= -1e-6)
            if np.isfinite(value[:, 0]).all() and value[:, 0].min() >= -1e-6:
                static_candidates.append(index)
            dynamic_valid += bool(np.isfinite(value[:, 1]).all() and value[:, 1].min() >= -1e-6)
            prefix_valid += bool(np.isfinite(value[:horizon + 2]).all() and value[:horizon + 2].min() >= -1e-6)
            best_static = float(value[:, 0].min()) if best_static is None else max(best_static, float(value[:, 0].min()))
            best_dynamic = float(value[:, 1].min()) if best_dynamic is None else max(best_dynamic, float(value[:, 1].min()))
            if np.isfinite(value).all() and value.min() >= -1e-6:
                candidate['margin'] = float(value.min())
                valid.append(index)
    else:
        valid, static_candidates = [], []
    pre_detection_margin_limit = float(getattr(
        env, 'contact_risk_pre_detection_static_margin_limit', .35))
    detected_ever = bool(getattr(env.belief, 'detected_ever', False))
    pre_detection_active = bool(
        getattr(env, 'contact_risk_pre_detection', False) and not detected_ever)
    materialize_escape = bool(
        detected_ever or (pre_detection_active and best_static is not None and
                          best_static <= pre_detection_margin_limit))
    if materialize_escape:
        contact_escape_candidates = list(seed_detail.pop(
            '_contact_escape_candidates', []) or [])
        if not contact_escape_candidates:
            # Keep the bank arrays as references.  The parallel adviser will
            # copy only the selected extreme paths after the default risk gate
            # fires; serializing five raw candidates here defeats lazy timing.
            contact_escape_paths = seed_detail.pop('_contact_escape_paths', None)
            contact_escape_controls = seed_detail.pop('_contact_escape_controls', None)
            contact_escape_indices = list(seed_detail.pop(
                '_contact_escape_indices', []) or [])
    else:
        # Do not let large raw arrays escape in the ordinary result packet.
        seed_detail.pop('_contact_escape_candidates', None)
        seed_detail.pop('_contact_escape_paths', None)
        seed_detail.pop('_contact_escape_controls', None)
        seed_detail.pop('_contact_escape_indices', None)
    information = []
    if information_probe:
        distinct = set()
        for index in sorted(static_candidates, key=lambda j:candidates[j]['task_cost']):
            candidate = candidates[index]
            if candidate['seed_index'] in distinct:
                continue
            distinct.add(candidate['seed_index'])
            information.append(dict(index=index, seed_index=candidate['seed_index'],
                execution_horizon=candidate['execution_horizon'],
                **negative_observation_probe(env, candidate['path'])))
            if len(information) >= 3:
                break
    # Retain different executable returns, ordered by actual task progress.
    eligible = static_candidates if conditional else valid
    ranked = sorted(eligible, key=lambda j: (candidates[j]['task_cost'], candidates[j]['execution_horizon']))
    selected, signatures = [], []
    for rank_position,index in enumerate(ranked):
        candidate = candidates[index]
        controls = candidate['controls']
        signature = controls[np.linspace(1, len(controls) - 1, 10, dtype=int)] / [3., .65]
        if signatures and min(np.linalg.norm(signature - other) for other in signatures) < .15:
            continue
        if conditional:
            from .conditional_return import ConditionalReturnPlan
            plan = ConditionalReturnPlan(env.tick, candidate['path'], controls, 'conditional_return', str(index))
        else:
            plan = PrefixPlan(env.tick, candidate['path'], controls, 'rejoining_contract', str(index))
        check, exact, _ = plan.verify(env.safety, env.ego, current, env.belief)
        if not check['valid']:
            assert conditional
            continue
        assert abs(exact - plan.path[:len(exact)]).max() < 1e-8
        whole = prediction(env.ego, controls, env.cfg) if conditional else exact
        assert abs(whole - plan.path).max() < 1e-8
        plan.path = whole
        plan.execution_horizon = candidate['execution_horizon']
        plan.rejoin_detail = {k:v for k,v in candidate.items() if k not in ('path', 'controls')}
        description = None
        if include_features:
            margin = margins[:len(plan.path), index]
            base = descriptor(view, plan.path, controls, dict(finite=False,
                static=float(margin[:, 0].min()), full=float(margin.min())))
            samples = np.linspace(0, len(margin) - 1, 6, dtype=int)
            description = np.r_[base, np.clip(margin[samples], -10, 10).ravel() / 10.].astype(np.float32)
        selected.append(dict(index=index, plan=plan, check=check,
            descriptor=description))
        signatures.append(signature)
        if diverse and len(selected)==1:
            def distance_to_first(j):
                u=candidates[j]['controls']
                sample=u[np.linspace(1,len(u)-1,10,dtype=int)]/[3.,.65]
                return (-float(np.linalg.norm(sample-signature)),candidates[j]['task_cost'])
            ranked[rank_position+1:]=sorted(ranked[rank_position+1:],key=distance_to_first)
        if len(selected) >= maximum:
            break
    return state, selected, dict(total=len(candidates), valid=len(valid),
        selected=[x['index'] for x in selected], seed_bank=seed_detail,
        _contact_escape_candidates=contact_escape_candidates,
        _contact_escape_paths=contact_escape_paths,
        _contact_escape_controls=contact_escape_controls,
        _contact_escape_indices=contact_escape_indices,
        contact_escape_extremes=contact_escape_extremes,
        contact_risk_pre_detection_materialized=materialize_escape,
        contact_risk_pre_detection_static_margin_limit=pre_detection_margin_limit,
        static_valid=static_valid, dynamic_valid=dynamic_valid, prefix_valid=prefix_valid,
        best_static_margin=best_static, best_dynamic_margin=best_dynamic,
        negative_observation_branches=information,
        full_return_commands_required=True, handoff_on_reference=True,
        conditional_return=conditional, full_dynamic_return_verified=not conditional,
        undetected_speed_cap=speed_cap,
        command_diverse_alternative=diverse,
        rejoin_distance_limit_m=.45, rejoin_heading_limit_rad=.4,
        hidden_truth_used=False, persistent_certified=False)
