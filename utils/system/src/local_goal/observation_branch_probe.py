"""Conditional no-detection checks of fixed, queue-compatible finite paths.

This is an offline diagnostic. All controls are fixed from the source lawful
view; hypothetical future observations never become actual plant inputs.
"""
from copy import copy
from hashlib import sha256

import numpy as np

from src.stage3d.occupancy import CachedOccupancy
from src.stage3e.execution import prediction, propagated
from .window_chain import initialize, bank, composed, NAMES


MODES = ('no_observation', 'no_detection_at_join', 'no_detection_each_boundary')


def interval_check(view, path, mode, join):
    """Check each interval BEFORE observing its final boundary.

    Keep the baseline's maximum speed over the entire fixed path, disk
    enclosure and half-interval padding. Only the observation update changes.
    A no-detection branch can be impossible when a target is known present;
    it remains only an optimistic diagnostic, never a safety admission rule.
    """
    assert mode in MODES
    c = view.cfg
    belief = propagated(view.belief, view.tick)
    occupancy = CachedOccupancy(view.graph, c)
    speed = float(path[:, 3].max())
    target_speed = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
    enclosure = view.safety.radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin']
    padding = (speed+target_speed)*c['dt']/2
    static = view.safety.static_margin(path[:, :2])-speed*c['dt']/2
    margins = np.empty((len(path)-1, 2))
    counts = [len(belief.active)]
    removed = []
    for offset in range(len(path)-1):
        assert belief.tick == view.tick+offset
        occupancy.update(belief)
        dynamic = []
        for endpoint in [offset, offset+1]:
            tree = occupancy.tree(view.tick+endpoint)
            dynamic.append(100. if tree is None else
                float(tree.query(path[endpoint, :2])[0])-enclosure-padding)
        margins[offset] = min(static[offset:offset+2]), min(dynamic)
        belief.transition(view.tick+offset+1)
        observe = mode == 'no_detection_each_boundary' or (
            mode == 'no_detection_at_join' and offset+1 == join)
        update = belief.observe(path[offset+1, :2], None) if observe else None
        removed.append(0 if update is None else update['removed'])
        counts.append(len(belief.active))
    return dict(margins=margins, active_counts=np.asarray(counts),
        removed=np.asarray(removed), final_active=belief.active.copy())


def inspect(view, verify_all_no_observation=False):
    """Use the existing 14 x 14 family and identical paths in every condition."""
    assert not any(hasattr(view, key) for key in ['target', 'truth_edge', 'hidden_exists', 'truth_rng'])
    initialize(view.safety, view.ego, view.belief, view.parameters)
    lead = prediction(view.ego, [view.current], view.cfg)[-1]
    p, u = bank(view.safety, lead[None], view.current[None])
    p, u = p[:, 0], u[:, 0]
    h = view.parameters['moving_prefix_ticks']
    pack = composed(view.safety, view.ego, view.current, view.belief, p[:h+1], u[:h])
    whole = pack['whole'].reshape(len(pack['whole']), -1, 4)
    suffix = pack['controls']
    inputs = np.concatenate([
        np.broadcast_to(view.current, (1, len(NAMES), len(NAMES), 2)),
        np.broadcast_to(u[:h, :, None], (h, len(NAMES), len(NAMES), 2)), suffix,
    ]).reshape(len(whole)-1, -1, 2)
    baseline = pack['margins'].reshape(len(whole), -1, 2)
    assert np.array_equal(inputs[0], np.broadcast_to(view.current, inputs[0].shape))
    assert np.array_equal(whole[1], np.broadcast_to(lead, whole[1].shape))
    rates = np.asarray([view.cfg['a_rate'], view.cfg['k_rate']])*view.cfg['dt']
    assert np.max(np.abs(np.diff(inputs, axis=0))-rates) <= 1e-8
    rest = (whole[-1, :, 3] == 0.) & (inputs[-1, :, 0] <= 0.)
    assert np.all(inputs[:, :, 0] >= view.cfg['amin']-1e-8)
    assert np.all(inputs[:, :, 0] <= view.cfg['amax']+1e-8)
    assert np.all(np.abs(inputs[:, :, 1]) <= view.cfg['kmax']+1e-8)
    fixed = baseline.min(axis=(0, 2))
    assert np.array_equal((fixed >= -1e-6) & rest, pack['finite'].reshape(-1))
    prefix = baseline[:h+2].min(axis=(0, 2)) >= -1e-6
    keys, canonical, representatives = {}, [], []
    for index in range(whole.shape[1]):
        key = sha256(whole[:, index].tobytes()+inputs[:, index].tobytes()).hexdigest()
        if key not in keys:
            keys[key] = len(representatives)
            representatives.append(index)
        canonical.append(keys[key])
    margins = np.empty((2, len(whole)-1, len(representatives), 2))
    counts = np.empty((2, len(whole), len(representatives)), dtype=int)
    removed = np.empty((2, len(whole)-1, len(representatives)), dtype=int)
    parity = []
    for unique, index in enumerate(representatives):
        if verify_all_no_observation or unique == 0:
            unchanged = interval_check(view, whole[:, index], 'no_observation', h+1)
            expected = np.minimum(baseline[:-1, index], baseline[1:, index])
            error = float(np.abs(unchanged['margins']-expected).max())
            assert error <= 1e-10, (view.tick, index, error)
            parity.append(error)
        for condition, mode in enumerate(MODES[1:]):
            result = interval_check(view, whole[:, index], mode, h+1)
            margins[condition, :, unique] = result['margins']
            counts[condition, :, unique] = result['active_counts']
            removed[condition, :, unique] = result['removed']
            expected = np.minimum(baseline[:-1, index], baseline[1:, index])
            assert np.all(result['margins'] >= expected-1e-10), (view.tick, index, mode)
    rows = []
    distance = view.navigator.distance(whole[h+1, :, :2])
    source_distance = float(view.navigator.distance(view.ego[:2])[0])
    for index, unique in enumerate(canonical):
        row = dict(first=NAMES[index//len(NAMES)], suffix=NAMES[index%len(NAMES)],
            candidate=index, unique=unique, source_prefix_pass=bool(prefix[index]), strict_rest=bool(rest[index]),
            prefix_route_progress=source_distance-float(distance[index]),
            no_observation_margin=float(fixed[index]), no_observation_valid=bool(fixed[index] >= -1e-6 and rest[index]))
        for condition, mode in enumerate(MODES[1:]):
            value = float(margins[condition, :, unique].min())
            row[mode+'_margin'] = value
            row[mode+'_valid'] = bool(value >= -1e-6 and rest[index])
            row[mode+'_removed_edges'] = int(removed[condition, :, unique].sum())
            row[mode+'_final_support'] = int(counts[condition, -1, unique])
        rows.append(row)
    summary = dict(tick=view.tick, candidates=len(rows), unique_fixed_paths=len(representatives),
        horizon_intervals=len(inputs), join_offset=h+1, source_support=len(view.belief.active),
        source_detected_ever=bool(view.belief.detected_ever),
        source_prefix_candidates=int(prefix.sum()),
        valid_by_condition={mode: sum(row[mode+'_valid'] for row in rows) for mode in MODES},
        distinct_valid_first_families={mode: sorted({r['first'] for r in rows if r[mode+'_valid']}) for mode in MODES},
        maximum_no_observation_parity_error=max(parity), no_observation_parity_paths=len(parity),
        all_controls_fixed_before_observations=True, first_committed_input_preserved=True,
        interval_checked_before_endpoint_observation=True, baseline_global_speed_padding_preserved=True,
        hypothetical_no_detection_only=True, covers_detection_branches=False,
        hidden_truth_used=False, persistent_certified=False, dispatched=False)
    return dict(summary=summary, rows=rows, arrays=dict(
        paths=whole, controls=inputs, baseline_point_margins=baseline,
        conditional_interval_margins=margins, conditional_active_counts=counts,
        conditional_removed_edges=removed, representatives=np.asarray(representatives),
        canonical=np.asarray(canonical), source_state=view.ego, source_current=view.current,
        source_active=view.belief.active, source_memory=view.belief.memory, source_expiry=view.belief.expiry))
