"""One bounded observation-conditioned recovery join under a shared queue.

The common prefix is checked before the join observation. Each conservative
posterior cover must then admit an original stopped backup, including the
already committed next input. All branches end at the same absolute tick.
No success here is a recursive or permanent safety certificate.
"""
from time import perf_counter

import numpy as np

from src.local_goal.terminal_extension_fast import route_copy
from src.local_goal.window_chain import initialize, bank, NAMES
from src.stage3e.execution import prediction, propagated
from tools.probe_detection_cover_visible import groups_with_visibility


def packet_view(packet):
    from tools.probe_detection_cover import source_view
    view, _ = source_view('symdev_22996001_0', packet['source_tick'])
    view.ego = np.asarray(packet['state'], float)
    view.current = np.asarray(packet['committed_input'], float)
    view.tick = int(packet['detection_tick'])
    view.belief = propagated(view.belief, view.tick)
    view.belief.observe(view.ego[:2], np.asarray(packet['witness']['detection'], float))
    assert np.array_equal(view.belief.active, packet['witness']['posterior_active'])
    initialize(view.safety, view.ego, view.belief, view.parameters)
    return view


def prefix_bank(view):
    lead = prediction(view.ego, [view.current], view.cfg)[-1]
    paths, controls = bank(view.safety, lead[None], view.current[None])
    paths, controls = paths[:, 0], controls[:, 0]
    whole = np.concatenate([np.broadcast_to(view.ego, (1, len(NAMES), 4)), paths])
    inputs = np.concatenate([np.broadcast_to(view.current, (1, len(NAMES), 2)), controls])
    assert np.array_equal(whole[1], np.broadcast_to(lead, (len(NAMES), 4)))
    return whole, inputs


def padded(safety, paths, tick, whole_speed):
    """Keep original WHOLE-branch speed padding on both sides of the join."""
    margins = safety.adjusted(paths, tick)
    local = paths[:, :, 3].max(axis=0)
    extra = np.maximum(0., whole_speed-local)*safety.cfg['dt']/2
    margins[:, :, 0] -= extra[None]
    margins[:, :, 1] -= np.where(margins[:, :, 1] < 90., extra[None], 0.)
    return margins


def outcomes(belief, origin):
    """2r center covers include every exact detection posterior; absence too."""
    no = propagated(belief, belief.tick)
    no.observe(origin, None)
    groups, omitted = groups_with_visibility(belief, origin)
    values = [dict(name='no_detection', active=no.active.copy(), representative=None)]
    values += [dict(name=f'detection_cover_{i}', active=ids.copy(), representative=center)
               for i, (center, ids) in enumerate(groups)]
    return values, omitted


def backup_at_join(view, prefix, inputs, prior, active, comparison_intervals, parity=False):
    h = len(prefix)-1
    c = view.cfg
    posterior = propagated(prior, prior.tick)
    posterior.active = np.asarray(active, int).copy()
    safety = route_copy(view)
    initialize(safety, prefix[-1], posterior, view.parameters)
    committed = inputs[h]
    lead = prediction(prefix[-1], [committed], c)[-1]
    p, u = bank(safety, lead[None], committed[None])
    p, u = p[:, 0], u[:, 0]
    tail = np.concatenate([np.broadcast_to(prefix[-1], (1, len(NAMES), 4)), p])
    tail_inputs = np.concatenate([np.broadcast_to(committed, (1, len(NAMES), 2)), u])
    whole = np.concatenate([np.broadcast_to(prefix[:-1, None], (h, len(NAMES), 4)), tail])
    controls = np.concatenate([np.broadcast_to(inputs[:h, None], (h, len(NAMES), 2)), tail_inputs])
    count = comparison_intervals-len(controls)
    assert count >= 0
    for _ in range(count):
        controls = np.concatenate([controls, controls[-1:]])
        whole = np.concatenate([whole, prediction(whole[-1], [controls[-1]], c)[-1:]])
    assert np.array_equal(whole[:h+1], np.broadcast_to(prefix[:, None], (h+1, len(NAMES), 4)))
    assert np.array_equal(controls[h], np.broadcast_to(committed, (len(NAMES), 2)))
    assert np.max(np.abs(np.diff(controls, axis=0))-np.asarray([c['a_rate'], c['k_rate']])*c['dt']) <= 1e-8
    assert np.min(controls[:, :, 0]) >= c['amin']-1e-8 and np.max(controls[:, :, 0]) <= c['amax']+1e-8
    assert np.max(np.abs(controls[:, :, 1])) <= c['kmax']+1e-8
    speed = whole[:, :, 3].max(axis=0)
    # Only source information is allowed to justify arrival at the join.
    view.safety.prepare(view.belief, view.map)
    head_margins = padded(view.safety, whole[:h+1], view.tick, speed)
    safety.prepare(posterior, view.map)
    tail_margins = padded(safety, whole[h:], prior.tick, speed)
    values = np.minimum(head_margins.min(axis=(0, 2)), tail_margins.min(axis=(0, 2)))
    rest = (whole[-1, :, 3] == 0.) & (controls[-1, :, 0] <= 0.)
    valid = rest & (values >= -1e-6)
    parity_error = None
    if parity:
        assert np.array_equal(posterior.active, prior.active)
        original = view.safety.adjusted(whole, view.tick)
        split = np.concatenate([head_margins[:-1], tail_margins])
        parity_error = float(np.max(np.abs(original-split)))
        assert parity_error <= 1e-10, parity_error
    best = int(np.argmax(np.where(rest, values, -np.inf)))
    return dict(valid=bool(valid.any()), valid_families=[NAMES[i] for i in np.flatnonzero(valid)],
        best_family=NAMES[best], best_margin=float(values[best]), margins=values.tolist(),
        best_head_margin=float(head_margins[:, best].min()), best_tail_margin=float(tail_margins[:, best].min()),
        original_global_speed_padding=True, prior_only_before_join=True,
        committed_input_at_join=committed.tolist(), absolute_end_tick=int(view.tick+comparison_intervals),
        padded_hold_intervals=count, parity_error=parity_error,
        best_path=whole[:, best], best_controls=controls[:, best],
        persistent_certified=False)


def inspect(view, family, join, comparison_intervals):
    began = perf_counter()
    all_paths, all_controls = prefix_bank(view)
    prefix, inputs = all_paths[:join+1, family], all_controls[:, family]
    prior = propagated(view.belief, view.tick+join)
    cases, omitted = outcomes(prior, prefix[-1, :2])
    baseline = backup_at_join(view, prefix, inputs, prior, prior.active, comparison_intervals, parity=True)
    checks, paths, controls = [], [baseline.pop('best_path')], [baseline.pop('best_controls')]
    for outcome in cases:
        result = backup_at_join(view, prefix, inputs, prior, outcome['active'], comparison_intervals)
        paths.append(result.pop('best_path'))
        controls.append(result.pop('best_controls'))
        checks.append(dict(name=outcome['name'], active=outcome['active'].tolist(),
            representative=None if outcome['representative'] is None else outcome['representative'].tolist(), **result))
    progress = float(view.navigator.distance(view.ego[:2])[0])-float(view.navigator.distance(prefix[-1, :2])[0])
    value = dict(source_tick=view.tick, family=NAMES[family], family_index=family,
        join_offset=join, join_tick=view.tick+join, join_state=prefix[-1].tolist(),
        source_support=len(view.belief.active), join_prior_support=len(prior.active),
        prefix_navigation_progress_m=progress, committed_input=inputs[join].tolist(),
        prior_no_observation_baseline=baseline, outcomes=checks, omitted_invisible_disk_hosts=omitted,
        detection_covers=len(cases)-1, all_outcomes_passed=all(r['valid'] for r in checks),
        no_detection_passed=checks[0]['valid'], minimum_best_margin=min(r['best_margin'] for r in checks),
        failed_outcomes=[r['name'] for r in checks if not r['valid']],
        wall_s=perf_counter()-began, model_backup_calls=len(cases)+1,
        persistent_certified=False, dispatched=False, new_physical_intervals=0)
    return value, dict(best_paths=np.array(paths), best_controls=np.array(controls),
        prefix=prefix, prefix_controls=inputs[:join+1])
