"""Causal fixed-boundary execution; finite checks are not invariance claims."""
from copy import copy
from time import perf_counter
import numpy as np
from src.stage2b.motion import move_batch
from src.stage2.safety import SCALE
from src.stage3d import native


def propagated(belief, tick):
    b = copy(belief)
    b.active, b.memory, b.expiry = belief.active.copy(), belief.memory.copy(), belief.expiry.copy()
    for t in range(belief.tick+1, int(tick)+1):
        b.transition(t)
    return b


def prediction(state, controls, cfg):
    path = [np.asarray(state).copy()]
    for u in controls:
        path.append(move_batch(path[-1], u, cfg['dt'], cfg['vmax']))
    return np.array(path)


def checked(safety, path, controls, belief):
    """Recheck one common prefix and continuation at absolute original ticks."""
    safety.prepare(belief, safety.map)
    margins = safety.adjusted(np.asarray(path)[:, None, :], belief.tick)[:, 0]
    immediate = margins[:min(len(margins), 9)].min()
    static = margins[:, 0].min()
    full = margins.min()
    strict_rest = bool(np.asarray(path)[-1, 3] == 0. and np.asarray(controls)[-1, 0] <= 0.)
    return dict(static=float(static), full=float(full), immediate=float(immediate), strict_rest=strict_rest,
                finite=bool(full >= -1e-6 and strict_rest), immediate_valid=bool(static >= -1e-6 and immediate >= 0. and strict_rest))


def feedback(safety, state, current, belief):
    """Seven original route/lookout/brake branches, same 4.6 s constraints."""
    started = perf_counter()
    c = safety.cfg
    lead = prediction(state, [current], c)
    future = propagated(belief, belief.tick+1)
    if safety.lookout is None:
        safety.initialize_lookout(belief, state)
    elif belief.tick % c['target_period_steps'] == 0 and safety.last_lookout_update != belief.tick:
        safety.update_lookout(belief, state)
    original = safety.navigator
    # Unselected proposal branches share the native batch allocation; only the
    # three feedback branches per route are retained below.
    if not hasattr(safety, 'proposal_action'):
        safety.proposal_action = np.zeros(2)
    paths, inputs = [], []
    try:
        for nav in [original, safety.lookout]:
            safety.navigator = nav
            if native.lib is not None:
                p, u = native.rollouts(safety, lead[-1], current)
                begin = 2*len(safety.policies)
                p, u = p[:, begin:begin+3], u[:, begin:begin+3]
            else:
                p = np.empty((safety.steps+1, 3, 4)); p[0] = lead[-1]
                u = np.empty((safety.steps, 3, 2)); last = np.tile(current, (3, 1))
                rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
                for i in range(safety.steps):
                    desired = nav.actions(p[i], np.array([1.2, 1.6, 2.])) if i < safety.brake_tick else np.tile([c['amin'], 0.], (3, 1))
                    u[i] = np.clip(desired, np.maximum([c['amin'], -c['kmax']], last-rate), np.minimum([c['amax'], c['kmax']], last+rate))
                    p[i+1] = move_batch(p[i], u[i], c['dt'], c['vmax']); last = u[i]
            paths.append(p); inputs.append(u)
    finally:
        safety.navigator = original
    brake = np.empty((safety.steps+1, 1, 4)); brake[0, 0] = lead[-1]
    bu = np.empty((safety.steps, 1, 2)); last = current.copy()
    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
    for i in range(safety.steps):
        bu[i, 0] = np.clip([c['amin'], 0.], np.maximum([c['amin'], -c['kmax']], last-rate), np.minimum([c['amax'], c['kmax']], last+rate))
        brake[i+1, 0] = move_batch(brake[i, 0], bu[i, 0], c['dt'], c['vmax']); last = bu[i, 0]
    path = np.concatenate(paths+[brake], axis=1)
    controls = np.concatenate(inputs+[bu], axis=1)
    safety.prepare(belief, safety.map)
    whole = np.concatenate([np.tile(state, (1, 7, 1)), path], axis=0)
    margins = safety.adjusted(whole, belief.tick)
    static = margins[:, :, 0].min(axis=0)
    full = margins.min(axis=(0, 2)); immediate = margins[:9].min(axis=(0, 2))
    rest = (path[-1, :, 3] == 0.) & (controls[-1, :, 0] <= 0.)
    full_ok = (full >= -1e-6) & rest
    short_ok = (static >= -1e-6) & (immediate >= 0.) & rest
    route = safety.navigator.distance(path[12, :, :2])
    change = np.linalg.norm((controls[0]-current)/SCALE, axis=1)
    cost = route+.15*change
    options = np.flatnonzero(full_ok)
    scope = 'finite_full'
    if not len(options):
        options = np.flatnonzero(short_ok); scope = 'finite_prefix_only'
    if not len(options):
        options = np.arange(7); scope = 'best_effort_no_valid_backup'
        chosen = int(options[np.argmax(immediate[options]-.01*cost[options])])
    else:
        chosen = int(options[np.argmin(cost[options])])
    return dict(control=controls[0, chosen], controls=controls[:, chosen], path=path[:, chosen],
        scope=scope, finite=bool(full_ok[chosen]), immediate_valid=bool(short_ok[chosen]),
        static=float(static[chosen]), full=float(full[chosen]), immediate=float(immediate[chosen]),
        chosen=chosen, compute_ms=1000*(perf_counter()-started), branches=7)
