"""Bounded sensor-feedback diagnostic from constructed first-detection packets.

The evaluator owns the scripted target. The controller gets only current ego,
belief, map, command and routes; it cannot access the script or target truth.
These recovery-only suffixes are neither a deployed planner nor certificates.
"""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.local_goal.window_chain import initialize, bank, NAMES
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction, propagated
from src.stage3e.env import ExecutionEnv


def choose(view):
    """Same full/prefix/best-effort priority as the original feedback, 14 laws.

    Entire-path speed padding, full static check, eight-interval prefix and
    strict stopped tail are retained. A prefix selection remains prefix-only.
    """
    assert not any(hasattr(view, k) for k in
                   ['truth_edge', 'target', 'truth_rng', 'hidden_exists', 'script'])
    began = perf_counter()
    s, c, x, current, b = view.safety, view.cfg, view.ego, view.current, view.belief
    initialize(s, x, b, view.parameters)
    lead = prediction(x, [current], c)[-1]
    p, u = bank(s, lead[None], current[None])
    p, u = p[:, 0], u[:, 0]
    whole = np.concatenate([np.broadcast_to(x, (1, len(NAMES), 4)), p])
    margins = s.adjusted(whole, b.tick)
    static = margins[:, :, 0].min(axis=0)
    full = margins.min(axis=(0, 2))
    immediate = margins[:9].min(axis=(0, 2))
    rest = (p[-1, :, 3] == 0.) & (u[-1, :, 0] <= 0.)
    full_ok = (full >= -1e-6) & rest
    short_ok = (static >= -1e-6) & (immediate >= 0.) & rest
    cost = s.navigator.distance(p[12, :, :2]) + .15*np.linalg.norm((u[0]-current)/SCALE, axis=1)
    options = np.flatnonzero(full_ok)
    scope = 'finite_full'
    if not len(options):
        options = np.flatnonzero(short_ok)
        scope = 'finite_prefix_only'
    if len(options):
        index = int(options[np.argmin(cost[options])])
    else:
        index = int(np.argmax(immediate-.01*cost))
        scope = 'best_effort_no_valid_backup'
    rate = np.asarray([c['a_rate'], c['k_rate']])*c['dt']
    assert np.max(np.abs(u[0, index]-current)-rate) <= 1e-8
    assert np.max(np.abs(whole[1]-lead)) <= 1e-12
    return dict(control=u[0, index].copy(), selected=index, family=NAMES[index],
        scope=scope, finite=bool(full_ok[index]), immediate_valid=bool(short_ok[index]),
        full=float(full[index]), immediate=float(immediate[index]), static=float(static[index]),
        committed_interval_margin=float(margins[:2, index].min()),
        finite_branches=int(full_ok.sum()), prefix_branches=int(short_ok.sum()),
        all_full_margins=full.tolist(), all_immediate_margins=immediate.tolist(),
        selected_prediction_end_tick=int(b.tick+len(whole)-1),
        compute_ms=1000*(perf_counter()-began), persistent_certified=False)


class ScriptedChoices:
    """Evaluator-only replacement for choice(), validated against original turns."""
    def __init__(self, env, script):
        self.env, self.script = env, script

    def choice(self, choices, p=None):
        value = int(self.script[str(self.env.tick)])
        assert value in choices, (self.env.tick, value, choices)
        return value


def target_scripts(graph, host, start_tick, end_tick, cfg, anchor):
    """One persistent stop and each first turn followed by a fixed-anchor chase.

    The anchor is frozen before outcomes. Target choices never depend on the
    controller or realized ego, making the scripts identical in paired runs.
    This enumerates the first turn only, not the complete continuation tree.
    """
    period = cfg['target_period_steps']
    turns = list(range((start_tick//period+1)*period, end_tick+period, period))
    allowed = graph.turn_successors([host], np.deg2rad(cfg['target_max_turn_deg']))
    scripts = []
    for first in [None]+allowed.tolist():
        current, mapping = int(host), {}
        for j, tick in enumerate(turns):
            possible = graph.turn_successors([current], np.deg2rad(cfg['target_max_turn_deg']))
            if first is None:
                following = current
                assert np.array_equal(graph.starts[current], graph.ends[current])
            elif j == 0:
                following = int(first)
            else:
                costs = np.linalg.norm(graph.ends[possible]-anchor, axis=1)
                following = int(possible[np.lexsort((possible, costs))[0]])
            assert following in possible
            mapping[str(tick)] = following
            current = following
        scripts.append(dict(name='stationary' if first is None else f'turn_{first}_toward_anchor',
            first_edge=int(host if first is None else first), turns=mapping))
    assert len({tuple(x['turns'].values()) for x in scripts}) == len(scripts)
    return scripts


def make_evaluator(view, packet, script):
    """Restore only the saved source suffix, retaining original advance/observe."""
    from src.stage3d.safety import DynamicTerminalFilter
    env = ExecutionEnv.__new__(ExecutionEnv)
    env.cfg, env.map, env.graph = view.cfg, view.map, view.graph
    env.navigator = view.navigator
    env.goal = np.asarray(packet['goal'], float)
    env.ego = np.asarray(packet['state'], float)
    env.tick = int(packet['detection_tick'])
    env.truth_edge = int(packet['witness']['host_edge'])
    env.truth_offset = np.asarray(packet['witness']['constant_offset'], float)
    env.hidden_exists = True
    env.truth_rng = ScriptedChoices(env, script['turns'])
    env.target = env.target_position((env.tick % env.cfg['target_period_steps'])/env.cfg['target_period_steps'])
    env.safety = DynamicTerminalFilter(env.cfg, env.navigator, env.goal, 'dynamic_terminal_handover')
    env.safety.map = env.map
    env.prev_u = np.asarray(packet['previous_input'], float)
    env.waiting, env.min_gap, env.stalled_ticks = 0., 100., 0
    env.last_distance = float(np.linalg.norm(env.goal-env.ego[:2]))
    env.last_status = dict(backup_used=True, backup_failure=True)
    env.first_reveal = None
    env.belief = propagated(view.belief, env.tick)
    env.observe()
    assert np.array_equal(env.belief.active, packet['witness']['posterior_active'])
    assert np.max(np.abs(env.target-packet['witness']['detection'])) < 1e-10
    return env


def run_suffix(view, packet, script, mode, horizon):
    """Actual 20ms plant suffix, same one-interval command delay in both modes.

    Runtime is measured, not imposed as an asynchronous or wall-clock servo.
    A frozen-posterior controller deliberately discards later observations;
    the evaluator always maintains its own exact lawful sensor belief.
    """
    assert mode in ['frozen_posterior', 'sensor_feedback']
    from src.local_goal.terminal_extension_fast import route_copy
    from src.local_goal.branch_contact import classify
    env = make_evaluator(view, packet, script)
    safety = route_copy(view)
    controller_belief = propagated(env.belief, env.tick)
    current = np.asarray(packet['committed_input'], float)
    legal = SimpleNamespace(cfg=env.cfg, map=env.map, graph=env.graph,
        navigator=env.navigator, safety=safety, parameters=view.parameters,
        belief=controller_belief, ego=env.ego.copy(), current=current.copy(), tick=env.tick)
    rows, prediction_errors = [], []
    started = perf_counter()
    for offset in range(horizon):
        if mode == 'sensor_feedback':
            controller_belief = propagated(env.belief, env.tick)
        else:
            controller_belief = propagated(controller_belief, env.tick)
        assert controller_belief.covers(env.target), 'Frozen/observed support excluded the evaluator target'
        legal.belief, legal.ego, legal.current, legal.tick = controller_belief, env.ego.copy(), current.copy(), env.tick
        decision = choose(legal)
        if offset == 0:
            assert np.max(np.abs(np.asarray(decision['all_full_margins'])-packet['witness']['margins'])) < 1e-10, 'Initial saved backup mismatch'
        scheduled = decision.pop('control')
        expected = prediction(env.ego, [current], env.cfg)[-1]
        before, old_tick = env.ego.copy(), env.tick
        env.last_status = dict(backup_used=True, backup_failure=not decision['finite'])
        _, outcome = env.advance(current)
        error = float(np.max(np.abs(expected-env.ego)))
        assert error < 1e-10
        prediction_errors.append(error)
        sensor = env.update
        rows.append(dict(tick=old_tick, state=before.tolist(), state_after=env.ego.tolist(),
            physical_input=current.tolist(), scheduled_next_input=scheduled.tolist(),
            controller_active=controller_belief.active.tolist(), sensor_active_after=env.belief.active.tolist(),
            sensor_detection_after=bool(sensor['detection']), sensor_removed_after=int(sensor['removed']),
            decision=decision, success=outcome['success'], collision=outcome['collision'],
            timeout=outcome['timeout'], actuation_segments=outcome['segments'],
            evaluator_target_after=env.target.tolist(), evaluator_edge_after=int(env.truth_edge),
            predicted_vs_plant_error=error))
        if outcome['success'] or outcome['collision'] or outcome['timeout']:
            break
        current = scheduled
    classification = classify(env, rows)
    distance = float(env.navigator.distance(env.ego[:2])[0])
    start_distance = float(env.navigator.distance(np.asarray(packet['state'])[:2])[0])
    controls = np.array([r['physical_input'] for r in rows])
    positions = np.array([packet['state']]+[r['state_after'] for r in rows])[:, :2]
    travelled = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    tv = float(np.linalg.norm(np.diff(np.vstack([packet['previous_input'], controls])/SCALE, axis=0), axis=1).sum())
    value = dict(packet=packet['id'], source_tick=packet['source_tick'],
        candidate_aliases=packet['candidate_aliases'], script=script['name'], mode=mode,
        physical_intervals=len(rows), start_tick=int(packet['detection_tick']), end_tick=int(env.tick),
        success=bool(rows[-1]['success']), collision_flag=bool(rows[-1]['collision']),
        original_timeout=bool(rows[-1]['timeout']),
        probe_horizon_reached=len(rows) == horizon and not any(rows[-1][k] for k in ['success', 'collision', 'timeout']),
        **classification, waiting_s=float(env.waiting), path_length_m=travelled,
        navigation_progress_m=start_distance-distance, final_navigation_distance_m=distance,
        control_tv=tv, tv_per_m=tv/max(travelled, 1e-6), min_dynamic_gap_m=float(env.min_gap),
        finite_selection_intervals=sum(r['decision']['finite'] for r in rows),
        prefix_only_selection_intervals=sum(r['decision']['scope'] == 'finite_prefix_only' for r in rows),
        no_valid_selection_intervals=sum(r['decision']['scope'] == 'best_effort_no_valid_backup' for r in rows),
        negative_committed_interval_checks=sum(r['decision']['committed_interval_margin'] < -1e-6 for r in rows),
        controller_support_max=max(len(r['controller_active']) for r in rows),
        sensor_detection_intervals=sum(r['sensor_detection_after'] for r in rows),
        sensor_no_detection_intervals=sum(not r['sensor_detection_after'] for r in rows),
        first_finite_tick=next((r['tick'] for r in rows if r['decision']['finite']), None),
        decision_ms_p50=float(np.median([r['decision']['compute_ms'] for r in rows])),
        decision_ms_p95=float(np.percentile([r['decision']['compute_ms'] for r in rows], 95)),
        decision_ms_max=float(max(r['decision']['compute_ms'] for r in rows)),
        decision_over_80ms=sum(r['decision']['compute_ms'] > 80 for r in rows),
        maximum_prediction_plant_error=max(prediction_errors), wall_s=perf_counter()-started,
        first_committed_input_preserved=bool(np.array_equal(controls[0], packet['committed_input'])),
        actual_clock=False, independent_test=False, persistent_certified=False,
        full_past_target_history_reconstructed=False, controller_reads_future_truth=False)
    return rows, value
