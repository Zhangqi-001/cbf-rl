"""Finite backup-value guard for the unchanged delayed command executor.

The value is the largest worst-case margin in the existing seven-branch
backup family. A one-boundary successor is checked without assuming future
sensor information. Positive finite margins do not imply an invariant set.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .env import LocalEnv
from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch
from src.stage3e.execution import feedback as original_feedback, prediction
from src.stage3d import native


def backup_paths(safety, states, previous):
    """Vectorize the same route/lookout/brake feedback laws at several states."""
    c = safety.cfg
    states, previous = np.atleast_2d(states), np.atleast_2d(previous)
    count = len(states)
    path = np.empty((safety.steps + 1, count, 7, 4))
    controls = np.empty((safety.steps, count, 7, 2))
    path[0] = states[:, None, :]
    last = np.repeat(previous[:, None, :], 7, axis=1)
    rate = np.array([c['a_rate'], c['k_rate']]) * c['dt']
    speeds = np.tile([1.2, 1.6, 2.], count)
    for tick in range(safety.steps):
        desired = np.tile([c['amin'], 0.], (count, 7, 1))
        if tick < safety.brake_tick:
            for j, navigator in enumerate([safety.navigator, safety.lookout]):
                block = path[tick, :, j*3:j*3+3].reshape(-1, 4)
                if native.lib is None:
                    action = navigator.actions(block, speeds)
                else:
                    # Match the actual Stage3D C feedback family. Its target
                    # speeds are constant; CachedRoute.actions additionally
                    # slows at turns and is the older Python fallback rule.
                    point = navigator.waypoints[navigator.nearest(block[:, :2])]
                    relative = point-block[:, :2]
                    error = (np.arctan2(relative[:, 1], relative[:, 0])-block[:, 2]+np.pi)%(2*np.pi)-np.pi
                    action = np.c_[np.clip(1.8*(speeds-block[:, 3]), c['amin'], c['amax']),
                        np.clip(2*np.sin(error)/np.maximum(.5, np.linalg.norm(relative, axis=1)),
                                -c['kmax'], c['kmax'])]
                desired[:, j*3:j*3+3] = action.reshape(count, 3, 2)
        controls[tick] = np.clip(desired,
            np.maximum([c['amin'], -c['kmax']], last-rate),
            np.minimum([c['amax'], c['kmax']], last+rate))
        path[tick+1] = move_batch(path[tick], controls[tick], c['dt'], c['vmax'])
        last = controls[tick]
    return path, controls


def prepare(safety, state, belief):
    if safety.lookout is None:
        safety.initialize_lookout(belief, state)
    elif belief.tick % safety.cfg['target_period_steps'] == 0 and safety.last_lookout_update != belief.tick:
        safety.update_lookout(belief, state)
    safety.prepare(belief, safety.map)


def current_backup(safety, state, current, belief):
    prepare(safety, state, belief)
    lead = prediction(state, [current], safety.cfg)[-1]
    path, controls = backup_paths(safety, lead[None], current[None])
    path, controls = path[:, 0], controls[:, 0]
    whole = np.concatenate([np.tile(state, (1, 7, 1)), path])
    margins = safety.adjusted(whole, belief.tick)
    rest = (path[-1, :, 3] == 0.) & (controls[-1, :, 0] <= 0.)
    values = np.where(rest, margins.min(axis=(0, 2)), -np.inf)
    return lead, path, controls, values


def successor_backups(safety, state, current, belief, choices):
    """Keep the committed interval, then each trial input, then seven backups.

    The extra interval checks the same full backup horizon from the following
    decision boundary. No support is pruned using hypothetical observations.
    """
    c = safety.cfg
    choices = np.atleast_2d(choices)
    lead = prediction(state, [current], c)[-1]
    after_trial = move_batch(lead, choices, c['dt'], c['vmax'])
    path, controls = backup_paths(safety, after_trial, choices)
    count = len(choices)
    whole = np.concatenate([
        np.broadcast_to(state, (1, count, 7, 4)),
        np.broadcast_to(lead, (1, count, 7, 4)), path])
    # The remaining suffix begins at tick+1, including the trial input and
    # the original full backup family from tick+2.
    margins = safety.adjusted(whole.reshape(len(whole), -1, 4), belief.tick)
    margins = margins.reshape(len(whole), count, 7, 2)
    rest = (path[-1, :, :, 3] == 0.) & (controls[-1, :, :, 0] <= 0.)
    values = np.where(rest, margins[1:].min(axis=(0, 3)), -np.inf)
    return dict(path=path, controls=controls, whole=whole, margins=margins,
                rest=rest, values=values, best=values.max(axis=1))


def candidates(safety, current, original_inputs):
    c = safety.cfg
    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
    offsets = np.asarray([(a, k) for a in [-1., 0., 1.] for k in [-1., 0., 1.]])
    grid = np.clip(current + offsets*rate,
        np.maximum([c['amin'], -c['kmax']], current-rate),
        np.minimum([c['amax'], c['kmax']], current+rate))
    values, seen = [], set()
    for action in np.concatenate([original_inputs, grid]):
        key = tuple(float(z) for z in action)
        if key not in seen:
            seen.add(key)
            values.append(action.copy())
    values = np.asarray(values)
    assert np.all(np.abs(values-current) <= rate+1e-10)
    return values


def reserve_feedback(safety, state, current, belief, mode):
    started = perf_counter()
    lead, original_path, original_controls, original_values = current_backup(
        safety, state, current, belief)
    value = float(original_values.max())
    threshold = float(np.exp(-safety.cfg['stage3c_barrier_alpha']*safety.cfg['dt'])*max(0., value))
    choices = candidates(safety, current, original_controls[0])
    pack = successor_backups(safety, state, current, belief, choices)
    margins = pack['margins']
    static = margins[:, :, :, 0].min(axis=0)
    full = margins.min(axis=(0, 3))
    immediate = margins[:9].min(axis=(0, 3))
    finite = (full >= -1e-6) & pack['rest']
    short = (static >= -1e-6) & (immediate >= 0.) & pack['rest']
    route = safety.navigator.distance(pack['whole'][13].reshape(-1, 4)[:, :2]).reshape(full.shape)
    change = np.linalg.norm((choices-current)/SCALE, axis=1)
    cost = route + .15*change[:, None]
    guard_ok = pack['values'] >= threshold-1e-6
    is_guard = mode.startswith('reserve_guard')
    eligible = finite & (guard_ok if is_guard else True)
    scope = 'reserve_guard_finite' if is_guard else 'matched_library_finite'
    if eligible.any():
        selected = np.argmin(np.where(eligible, cost, np.inf))
    else:
        scope = 'reserve_guard_infeasible' if is_guard else 'matched_library_prefix_only'
        if mode == 'reserve_guard_reference_fallback':
            reference = original_feedback(safety, state, current, belief)
            index = np.flatnonzero(np.max(np.abs(choices-reference['control']), axis=1) < 1e-10)
            assert len(index)
            detail = dict(current_value=value, threshold=threshold,
                selected_next_value=float(pack['best'][index[0]]), best_next_value=float(pack['best'].max()),
                guard_satisfied=False, choices=len(choices), finite_pairs=int(finite.sum()),
                guard_pairs=0, permanent_certificate=False, future_observation_assumed=False,
                reference_fallback=True, fallback_original_scope=reference['scope'])
            safety._reserve_context = dict(tick=int(belief.tick), state=state.copy(), current=current.copy(),
                value=value, threshold=threshold, mode=mode, feedback=detail)
            reference.update(scope='reserve_guard_reference_fallback_'+reference['scope'], reserve=detail,
                             compute_ms=1000*(perf_counter()-started))
            return reference
        if is_guard:
            # Best-effort reserve ascent is explicitly unverified. Keep the
            # static/prefix filters if any such branch exists.
            allowed = short if short.any() else np.ones_like(short)
            best = np.max(np.where(allowed, pack['values'], -np.inf))
            tied = allowed & (pack['values'] >= best-1e-9)
            selected = np.argmin(np.where(tied, cost, np.inf))
        elif short.any():
            selected = np.argmin(np.where(short, cost, np.inf))
        else:
            scope = 'matched_library_best_effort'
            selected = np.argmax(immediate-.01*cost)
    a, b = np.unravel_index(selected, full.shape)
    controls = np.concatenate([choices[a][None], pack['controls'][:, a, b]])
    path = np.concatenate([lead[None], pack['path'][:, a, b]])
    detail = dict(current_value=value, threshold=threshold,
        selected_next_value=float(pack['values'][a, b]), best_next_value=float(pack['best'].max()),
        guard_satisfied=bool(finite[a, b] and guard_ok[a, b]),
        choices=len(choices), finite_pairs=int(finite.sum()), guard_pairs=int((finite & guard_ok).sum()),
        permanent_certificate=False, future_observation_assumed=False)
    safety._reserve_context = dict(tick=int(belief.tick), state=state.copy(), current=current.copy(),
        value=value, threshold=threshold, mode=mode, feedback=detail)
    return dict(control=choices[a].copy(), controls=controls, path=path,
        scope=scope, finite=bool(finite[a, b]), immediate_valid=bool(short[a, b]),
        static=float(static[a, b]), full=float(full[a, b]), immediate=float(immediate[a, b]),
        chosen=int(selected), compute_ms=1000*(perf_counter()-started),
        branches=int(full.size), reserve=detail)


def reserve_checked(original, safety, path, controls, belief):
    result = original(safety, path, controls, belief)
    context = getattr(safety, '_reserve_context', None)
    if context is None or not context['mode'].startswith('reserve_guard'):
        return result
    assert context['tick'] == belief.tick
    assert np.max(np.abs(context['state']-path[0])) < 1e-8
    pack = successor_backups(safety, context['state'], context['current'], belief, controls[0])
    reserve = float(pack['best'][0])
    passed = bool(reserve >= context['threshold']-1e-6)
    result.update(finite=bool(result['finite'] and passed),
        immediate_valid=bool(result['immediate_valid'] and passed),
        reserve_guard_passed=passed, next_backup_value=reserve,
        backup_threshold=context['threshold'])
    return result


@contextmanager
def hooks(mode):
    # Globals are swapped only inside one synchronous decision in an isolated
    # worker. Other processes and the preserved source files are unaffected.
    import src.stage4a_verification.controlled_clock as clock
    old_feedback, old_checked = clock.feedback, clock.checked
    clock.feedback = lambda s, x, u, b: reserve_feedback(s, x, u, b, mode)
    clock.checked = lambda s, p, u, b: reserve_checked(old_checked, s, p, u, b)
    try:
        yield
    finally:
        clock.feedback, clock.checked = old_feedback, old_checked


class ReserveEnv(LocalEnv):
    reserve_mode = 'reserve_guard'

    def decide(self, observation):
        with hooks(self.reserve_mode):
            control, timing = super().decide(observation)
        context = getattr(self.safety, '_reserve_context', None)
        if context is not None:
            timing['backup_reserve_guard'] = dict(context['feedback'])
        return control, timing


def parity(safety, state, current, belief):
    """Check vectorized backup dynamics against the preserved native executor."""
    baseline = original_feedback(safety, state, current, belief)
    lead, path, controls, _ = current_backup(safety, state, current, belief)
    chosen = baseline['chosen']
    state_error = float(np.max(np.abs(path[:, chosen]-baseline['path'])))
    control_error = float(np.max(np.abs(controls[:, chosen]-baseline['controls'])))
    compared_branches = 1
    if native.lib is not None:
        original = safety.navigator
        try:
            for j, navigator in enumerate([original, safety.lookout]):
                safety.navigator = navigator
                reference_path, reference_controls = native.rollouts(safety, lead, current)
                begin = 2*len(safety.policies)
                state_error = max(state_error, float(np.max(np.abs(
                    path[:, j*3:j*3+3]-reference_path[:, begin:begin+3]))))
                control_error = max(control_error, float(np.max(np.abs(
                    controls[:, j*3:j*3+3]-reference_controls[:, begin:begin+3]))))
            compared_branches = 6 if chosen < 6 else 7
        finally:
            safety.navigator = original
    assert state_error < 1e-7 and control_error < 1e-7, (state_error, control_error)
    return dict(state_error=state_error, control_error=control_error,
        reference_branch=chosen, compared_states=len(path), compared_controls=len(controls),
        compared_branches=compared_branches)
