"""Refine join observations using information in the CURRENT exact detection.

A singleton graph edge and a noiseless point detection identify the model's
constant disk offset. Enumerate its lawful next edges, never evaluator truth.
The original disk enclosure and posterior update are retained for safety.
"""
from time import perf_counter

import numpy as np

from src.local_goal.observation_join import packet_view, prefix_bank, backup_at_join
from src.stage3e.execution import propagated


def identified_view(packet):
    view = packet_view(packet)
    assert len(view.belief.active) == 1, 'Offset identification requires a singleton posterior'
    detection = np.asarray(packet['witness']['detection'], float)
    view.identified_offset = detection-view.graph.positions(view.belief.active, view.belief.phase())[0]
    assert np.linalg.norm(view.identified_offset) <= view.cfg['initial_cell_radius']+1e-7
    # Do not read packet['witness']['constant_offset'] or evaluator scripts.
    return view


def exact_outcomes(view, prior, origin):
    c = view.cfg
    assert prior.tick//c['target_period_steps']-view.tick//c['target_period_steps'] == 1
    expected = view.graph.turn_successors(view.belief.active, np.deg2rad(c['target_max_turn_deg']))
    assert np.array_equal(prior.active, expected)
    points = view.graph.positions(expected, prior.phase())+view.identified_offset
    visible = view.map.visible(origin, points, c['sensor_range'])
    unique, host_rows = {}, []
    for host, point, detected in zip(expected, points, visible):
        b = propagated(prior, prior.tick)
        b.observe(origin, point if detected else None)
        assert int(host) in b.active and b.covers(point)
        key = (bool(detected), b.active.tobytes())
        if key not in unique:
            unique[key] = dict(name=f'exact_outcome_{len(unique)}', detection=bool(detected),
                active=b.active.tolist(), hosts=[], representative=point.tolist() if detected else None)
        unique[key]['hosts'].append(int(host))
        host_rows.append(dict(host=int(host), detection=bool(detected), point=point.tolist(),
            posterior=b.active.tolist(), outcome=unique[key]['name']))
    assert sorted(host for r in unique.values() for host in r['hosts']) == expected.tolist()
    return list(unique.values()), host_rows


def inspect(view, family, join, comparison_intervals, saved_coarse):
    began = perf_counter()
    paths, controls = prefix_bank(view)
    prefix, inputs = paths[:join+1, family], controls[:, family]
    prior = propagated(view.belief, view.tick+join)
    outcomes, hosts = exact_outcomes(view, prior, prefix[-1, :2])
    checks, best_paths, best_controls = [], [], []
    for outcome in outcomes:
        result = backup_at_join(view, prefix, inputs, prior, outcome['active'], comparison_intervals)
        best_paths.append(result.pop('best_path'))
        best_controls.append(result.pop('best_controls'))
        checks.append(dict(**outcome, **result))
    row = dict(packet=saved_coarse['packet'], source_tick=view.tick, family=saved_coarse['family'],
        family_index=family, join_offset=join, join_tick=prior.tick,
        join_state=prefix[-1].tolist(), committed_input=inputs[join].tolist(),
        prefix_navigation_progress_m=saved_coarse['prefix_navigation_progress_m'],
        identified_offset=view.identified_offset.tolist(),
        declared_next_target_edges=prior.active.tolist(), host_observation_cases=hosts,
        exact_observation_outcomes=len(checks), outcomes=checks,
        no_detection_possible=any(not r['detection'] for r in checks),
        detection_possible=any(r['detection'] for r in checks),
        all_outcomes_passed=all(r['valid'] for r in checks),
        minimum_best_margin=min(r['best_margin'] for r in checks),
        failed_outcomes=[r['name'] for r in checks if not r['valid']],
        exact_singleton_offset_assumption=True, original_safety_disk_radius_preserved=True,
        hidden_truth_used=False, future_actual_target_used=False,
        model_backup_calls=len(checks), wall_s=perf_counter()-began,
        persistent_certified=False, dispatched=False, new_physical_intervals=0)
    return row, dict(best_paths=np.array(best_paths),best_controls=np.array(best_controls),
        prefix=prefix,prefix_controls=inputs[:join+1])
