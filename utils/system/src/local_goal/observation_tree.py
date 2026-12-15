"""Finite, nonanticipative two-observation recovery tree.

Exact point observations identify the model offset at the current singleton
edge. Hypotheses are used to enumerate lawful future readings, never actual
future target states. Safety retains the original disk and belief update.
Leaves may be stopped or mobile, and are checked only to a fixed absolute
endpoint. No invariant terminal set or perpetual certificate is asserted.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter

import numpy as np

from src.local_goal.observation_join import padded, prefix_bank
from src.local_goal.terminal_extension_fast import route_copy
from src.local_goal.window_chain import initialize, NAMES
from src.stage3e.execution import propagated


class ModelBudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    limit: int
    bank_calls: int = 0
    paths: int = 0

    def charge(self):
        if self.bank_calls >= self.limit:
            raise ModelBudgetExceeded('Declared model-bank budget reached')
        self.bank_calls += 1
        self.paths += len(NAMES)


def advance_hypotheses(graph, ids, start, end, cfg):
    ids = np.asarray(ids, int).copy()
    for tick in range(start+1, end+1):
        if tick % cfg['target_period_steps'] == 0:
            ids = graph.turn_successors(ids, np.deg2rad(cfg['target_max_turn_deg']))
    return ids


def observations(view, tick, origin, hypotheses, offset):
    """Enumerate readings consistent with all earlier received readings.

The safety posterior is still exactly HiddenOccupancy.observe. The narrower
noiseless hypothesis set only rules out impossible future sensor readings.
"""
    prior = propagated(view.belief, tick)
    ids = advance_hypotheses(view.graph, hypotheses, view.belief.tick, tick, view.cfg)
    assert np.isin(ids, prior.active).all()
    points = view.graph.positions(ids, prior.phase())+offset
    visible = view.map.visible(origin, points, view.cfg['sensor_range'])
    groups = {}
    for edge, point, detected in zip(ids, points, visible):
        key = tuple(np.round(point, 10)) if detected else None
        if key not in groups:
            groups[key] = dict(detection=bool(detected), reading=point.copy() if detected else None, ids=[])
        groups[key]['ids'].append(int(edge))
    result = []
    for i, group in enumerate(groups.values()):
        posterior = propagated(prior, tick)
        posterior.observe(origin, group['reading'])
        compatible = np.asarray(group['ids'], int)
        assert np.isin(compatible, posterior.active).all()
        result.append(dict(index=i, detection=group['detection'],
            reading=group['reading'], hypotheses=compatible, belief=posterior))
    assert sorted(int(e) for g in result for e in g['hypotheses']) == ids.tolist()
    return result


def child_view(parent, state, current, belief):
    safety = route_copy(parent)
    initialize(safety, state, belief, parent.parameters)
    return SimpleNamespace(cfg=parent.cfg, parameters=parent.parameters, map=parent.map,
        graph=parent.graph, navigator=parent.navigator, ego=np.asarray(state).copy(),
        current=np.asarray(current).copy(), tick=int(belief.tick), belief=belief, safety=safety)


def paths(view, budget, mobile=False):
    budget.charge()
    brake_tick = view.safety.brake_tick
    try:
        if mobile:
            view.safety.brake_tick = view.safety.steps
        return prefix_bank(view)
    finally:
        view.safety.brake_tick = brake_tick


def check_leaf(view, ancestors, endpoint, budget, mobile=False):
    """Every ancestor segment is checked with its own pre-observation belief."""
    remaining = endpoint-view.tick
    all_p, all_u = paths(view, budget, mobile)
    assert 1 <= remaining <= len(all_u)
    leaf, leaf_inputs = all_p[:remaining+1], all_u[:remaining]
    whole = np.concatenate([np.broadcast_to(p[:-1, None], (len(p)-1, len(NAMES), 4))
                            for _, p, _ in ancestors]+[leaf])
    controls = np.concatenate([np.broadcast_to(u[:, None], (len(u), len(NAMES), 2))
                              for _, _, u in ancestors]+[leaf_inputs])
    assert len(whole) == len(controls)+1 and endpoint == ancestors[0][0].tick+len(controls)
    rates = np.array([view.cfg['a_rate'], view.cfg['k_rate']])*view.cfg['dt']
    assert np.max(np.abs(np.diff(controls, axis=0))-rates) < 1e-8
    assert controls[:, :, 0].min() >= view.cfg['amin']-1e-8
    assert controls[:, :, 0].max() <= view.cfg['amax']+1e-8
    assert np.max(np.abs(controls[:, :, 1])) <= view.cfg['kmax']+1e-8
    assert np.array_equal(leaf_inputs[0], np.broadcast_to(view.current, (len(NAMES), 2)))
    speed = whole[:, :, 3].max(axis=0)
    margins, parts = [], []
    for old, prefix, _ in ancestors:
        old.safety.prepare(old.belief, old.map)
        values = padded(old.safety, np.broadcast_to(prefix[:, None], (len(prefix), len(NAMES), 4)),
                        old.tick, speed)
        margins.append(values.min(axis=(0, 2)))
        parts.append(values)
    view.safety.prepare(view.belief, view.map)
    values = padded(view.safety, leaf, view.tick, speed)
    margins.append(values.min(axis=(0, 2)))
    parts.append(values)
    complete = np.minimum.reduce(margins)
    rest = (leaf[-1, :, 3] == 0.) & (leaf_inputs[-1, :, 0] <= 0.)
    eligible = np.ones(len(NAMES), bool) if mobile else rest
    valid = eligible & (complete >= -1e-6)
    # Ranking is only within an already checked leaf; it cannot change a
    # prefix chosen before this reading. Failure values are descriptive.
    costs = view.navigator.distance(leaf[-1, :, :2])
    chosen = int(np.argmin(np.where(valid, costs, np.inf))) if valid.any() else int(np.argmax(np.where(eligible, complete, -np.inf)))
    all_margins = np.concatenate([x[:-1] for x in parts[:-1]]+[parts[-1]])
    boundary = 0
    for earlier in parts[:-1]:
        boundary += len(earlier)-1
        all_margins[boundary] = np.minimum(all_margins[boundary], earlier[-1])
    assert np.allclose(all_margins.min(axis=(0, 2)), complete, rtol=0., atol=1e-12)
    return dict(kind='mobile' if mobile else 'stopped', valid=bool(valid.any()),
        valid_families=[NAMES[i] for i in np.flatnonzero(valid)], chosen=chosen,
        family=NAMES[chosen], margin=float(complete[chosen]),
        best_margin=float(np.max(np.where(eligible, complete, -np.inf))),
        all_margins=complete.tolist(), ancestor_margins=[float(x[chosen]) for x in margins[:-1]],
        tail_margin=float(margins[-1][chosen]), terminal_speed=float(leaf[-1, chosen, 3]),
        terminal_stopped=bool(rest[chosen]), remaining_intervals=int(remaining),
        terminal_navigation_distance_m=float(costs[chosen]),
        first_committed_input_preserved=True, persistent_certified=False), dict(
            path=whole[:, chosen], controls=controls[:, chosen], interval_margins=all_margins[:, chosen])


def reading_record(outcome):
    return dict(index=outcome['index'], detection=outcome['detection'],
        reading=None if outcome['reading'] is None else outcome['reading'].tolist(),
        true_model_hypotheses=outcome['hypotheses'].tolist(),
        safety_posterior=outcome['belief'].active.tolist())


def inspect(view, family, joins, horizon, budget, offset):
    began = perf_counter()
    calls_before = budget.bank_calls
    first, second = joins
    assert 0 < first < second < horizon
    endpoint = view.tick+horizon
    root_paths, root_inputs = paths(view, budget)
    root = root_paths[:first+1, family]
    queue_at_first = root_inputs[first, family]
    root_segment = (view, root, root_inputs[:first, family])
    initial = view.belief.active.copy()
    assert len(initial) == 1
    outcomes = observations(view, view.tick+first, root[-1, :2], initial, offset)
    first_rows, arrays = [], dict(root_path=root, root_inputs=root_inputs[:first+1, family])
    first_successes = []
    for outcome in outcomes:
        middle_view = child_view(view, root[-1], queue_at_first, outcome['belief'])
        middle_paths, middle_inputs = paths(middle_view, budget)
        length = second-first
        candidate_rows = []
        for j, name in enumerate(NAMES):
            middle = middle_paths[:length+1, j]
            middle_segment = (middle_view, middle, middle_inputs[:length, j])
            last_queue = middle_inputs[length, j]
            readings = observations(middle_view, view.tick+second, middle[-1, :2],
                                    outcome['hypotheses'], offset)
            leaf_rows = []
            for reading in readings:
                tail_view = child_view(middle_view, middle[-1], last_queue, reading['belief'])
                results = []
                for mobile in [False, True]:
                    result, saved = check_leaf(tail_view, [root_segment, middle_segment],
                                              endpoint, budget, mobile)
                    results.append(result)
                    key = f'first{outcome["index"]}_middle{j}_last{reading["index"]}_{result["kind"]}'
                    arrays.update({key+'_'+k: v for k, v in saved.items()})
                valid = [r for r in results if r['valid']]
                selected = min(valid, key=lambda r: r['terminal_navigation_distance_m']) if valid else max(results, key=lambda r: r['best_margin'])
                leaf_rows.append(dict(**reading_record(reading), valid=bool(valid),
                    selected_kind=selected['kind'], selected_family=selected['family'],
                    selected_margin=selected['margin'], best_margin=max(r['best_margin'] for r in results),
                    leaves=results))
            candidate_rows.append(dict(family=name, family_index=j,
                second_readings=len(leaf_rows), all_second_outcomes_passed=all(r['valid'] for r in leaf_rows),
                minimum_best_margin=min(r['best_margin'] for r in leaf_rows),
                prefix_navigation_distance_m=float(view.navigator.distance(middle[-1, :2])[0]),
                outcomes=leaf_rows))
        feasible = [r for r in candidate_rows if r['all_second_outcomes_passed']]
        selected = min(feasible, key=lambda r: r['prefix_navigation_distance_m']) if feasible else max(candidate_rows, key=lambda r: r['minimum_best_margin'])
        first_successes.append(bool(feasible))
        first_rows.append(dict(**reading_record(outcome), valid=bool(feasible),
            selected_middle=selected['family'], selected_middle_index=selected['family_index'],
            best_middle_minimum_margin=max(r['minimum_best_margin'] for r in candidate_rows),
            middle_candidates=candidate_rows))
        print(dict(root=NAMES[family], first_reading=outcome['index'],
            completed_middle_candidates=len(candidate_rows), legal_middle_candidates=len(feasible),
            best_margin=first_rows[-1]['best_middle_minimum_margin'],
            model_bank_calls=budget.bank_calls), flush=True)
    start = float(view.navigator.distance(view.ego[:2])[0])
    result = dict(source_tick=int(view.tick), family=NAMES[family], family_index=family,
        joins=joins, absolute_join_ticks=[int(view.tick+j) for j in joins], horizon_intervals=horizon,
        endpoint_tick=int(endpoint), first_readings=len(first_rows),
        all_outcomes_passed=all(first_successes), first_outcomes=first_rows,
        minimum_best_margin=min(r['best_middle_minimum_margin'] for r in first_rows),
        root_prefix_progress_m=start-float(view.navigator.distance(root[-1, :2])[0]),
        model_bank_calls=budget.bank_calls-calls_before,
        leaf_bank_paths=14*sum(len(r['outcomes'])*2 for f in first_rows for r in f['middle_candidates']),
        wall_s=perf_counter()-began, new_physical_intervals=0,
        future_actual_target_used=False, original_disk_and_padding=True,
        nonanticipative_two_observation_tree=True, persistent_certified=False,
        independent_test=False, promoted=False)
    return result, arrays
