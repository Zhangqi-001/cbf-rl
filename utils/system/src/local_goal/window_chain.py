"""Finite moving-prefix/backup composition under the unchanged command queue.

All routes and future occupancy come from the current lawful belief. The
second window is checked without assuming any future sensor observation.
Neither a successful composition nor repeated replanning is an invariant
certificate. These additions leave the preserved executor sources untouched.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .env import LocalEnv
from .forecast_route import ForecastRoute
from .reserve_guard import prepare, backup_paths
from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch
from src.stage3e.execution import feedback as reference_feedback, prediction
from src.stage3d import native


NAMES = ['route_1.2', 'route_1.6', 'route_2.0',
         'lookout_1.2', 'lookout_1.6', 'lookout_2.0', 'brake',
         'forecast_1.2', 'forecast_1.6', 'forecast_2.0',
         'arc_-0.65', 'arc_-0.35', 'arc_0.35', 'arc_0.65']


def initialize(safety, state, belief, parameters):
    prepare(safety, state, belief)
    if not hasattr(safety, '_chain_forecast'):
        safety._chain_forecast = ForecastRoute(safety.navigator, belief, parameters['route'])
    route = safety._chain_forecast
    update = route.update(belief, state) if route.due(belief) else None
    return update


def bank(safety, states, previous):
    """Fourteen exact rate-limited feedback laws, ending in the same stop tail.

The first seven match the native execution law, including constant target
speeds. Added arcs are finite forward steering manoeuvres, not reverse gear.
Routes remain fixed at the currently available observation during prediction.
"""
    assert native.lib is not None, 'This experiment requires the frozen native speed rule'
    c = safety.cfg
    states, previous = np.atleast_2d(states), np.atleast_2d(previous)
    n, m = len(states), len(NAMES)
    p = np.empty((safety.steps+1, n, m, 4))
    u = np.empty((safety.steps, n, m, 2))
    p[0] = states[:, None]
    last = np.repeat(previous[:, None], m, axis=1)
    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
    speeds = np.tile([1.2, 1.6, 2.], n)
    for t in range(safety.steps):
        desired = np.tile([c['amin'], 0.], (n, m, 1))
        if t < safety.brake_tick:
            for start, navigator in [(0, safety.navigator), (3, safety.lookout),
                                     (7, safety._chain_forecast)]:
                x = p[t, :, start:start+3].reshape(-1, 4)
                point = navigator.waypoints[navigator.nearest(x[:, :2])]
                rel = point-x[:, :2]
                error = (np.arctan2(rel[:, 1], rel[:, 0])-x[:, 2]+np.pi)%(2*np.pi)-np.pi
                desired[:, start:start+3] = np.c_[
                    np.clip(1.8*(speeds-x[:, 3]), c['amin'], c['amax']),
                    np.clip(2*np.sin(error)/np.maximum(.5, np.linalg.norm(rel, axis=1)),
                            -c['kmax'], c['kmax'])].reshape(n, 3, 2)
            desired[:, 10:, 0] = np.clip(1.8*(1.2-p[t, :, 10:, 3]), c['amin'], c['amax'])
            desired[:, 10:, 1] = [-.65, -.35, .35, .65]
        u[t] = np.clip(desired, np.maximum([c['amin'], -c['kmax']], last-rate),
                       np.minimum([c['amax'], c['kmax']], last+rate))
        p[t+1] = move_batch(p[t], u[t], c['dt'], c['vmax'])
        last = u[t]
    return p, u


def composed(safety, state, current, belief, prefix_path, prefix_inputs):
    """Check each fixed moving prefix followed by every complete backup.

prefix_path starts after the already committed input. At the join, both
physical state and the last actual input are retained. Occupancy is queried
at absolute ticks, including the committed interval and every new interval.
"""
    prefix_path, prefix_inputs = np.asarray(prefix_path), np.asarray(prefix_inputs)
    h, n = len(prefix_inputs), prefix_path.shape[1]
    assert len(prefix_path) == h+1
    p, u = bank(safety, prefix_path[-1], prefix_inputs[-1])
    m = p.shape[2]
    whole = np.concatenate([
        np.broadcast_to(state, (1, n, m, 4)),
        np.broadcast_to(prefix_path[:, :, None], (h+1, n, m, 4)), p[1:]])
    margins = safety.adjusted(whole.reshape(len(whole), n*m, 4), belief.tick)
    margins = margins.reshape(len(whole), n, m, 2)
    rest = (p[-1, :, :, 3] == 0.) & (u[-1, :, :, 0] <= 0.)
    full = margins.min(axis=(0, 3))
    finite = (full >= -1e-6) & rest
    return dict(path=p, controls=u, whole=whole, margins=margins,
                full=full, finite=finite, rest=rest)


def feedback(safety, state, current, belief, mode, parameters):
    began = perf_counter()
    update = initialize(safety, state, belief, parameters)
    lead = prediction(state, [current], safety.cfg)[-1]
    p, u = bank(safety, lead[None], current[None])
    p, u = p[:, 0], u[:, 0]
    whole = np.concatenate([np.broadcast_to(state, (1, len(NAMES), 4)), p])
    margins = safety.adjusted(whole, belief.tick)
    full = margins.min(axis=(0, 2))
    rest = (p[-1, :, 3] == 0.) & (u[-1, :, 0] <= 0.)
    finite = (full >= -1e-6) & rest
    cost = safety.navigator.distance(p[12, :, :2])+.15*np.linalg.norm((u[0]-current)/SCALE, axis=1)
    h = parameters['moving_prefix_ticks']
    pack = None
    if mode != 'expanded_library':
        pack = composed(safety, state, current, belief, p[:h+1], u[:h])
        eligible = pack['finite'].copy()
        if mode == 'same_family_chain':
            eligible &= np.eye(len(NAMES), dtype=bool)
        first_ok = eligible.any(axis=1)
    else:
        eligible = finite[:, None]
        first_ok = finite
    detail = dict(mode=mode, moving_prefix_ticks=h, library=len(NAMES),
        original_finite_branches=int(finite[:7].sum()), expanded_finite_branches=int(finite.sum()),
        eligible_prefixes=int(first_ok.sum()), finite_pairs=int(eligible.sum()),
        composition_checked=pack is not None, composition_finite=False,
        selected_first=None, selected_suffix=None, reference_fallback=False,
        route_update=update, future_observations_assumed=False,
        online_hidden_truth_used=False, persistent_certified=False)
    if first_ok.any():
        a = int(np.argmin(np.where(first_ok, cost, np.inf)))
        if pack is None:
            chosen_p, chosen_u = p[:, a], u[:, a]
            selected_margins = margins[:, a]
            b = a
        else:
            # Suffix ranking only resolves a common first-prefix tie. It
            # favours task distance at the suffix's 1.2 s state, then reserve.
            suffix_cost = safety.navigator.distance(pack['path'][12, a, :, :2])
            b = int(np.argmin(np.where(eligible[a], suffix_cost-.01*pack['full'][a], np.inf)))
            chosen_p = np.concatenate([p[:h+1, a], pack['path'][1:, a, b]])
            chosen_u = np.concatenate([u[:h, a], pack['controls'][:, a, b]])
            selected_margins = pack['margins'][:, a, b]
        detail.update(selected_first=NAMES[a], selected_suffix=NAMES[b],
            composition_finite=pack is not None,
            selected_original_window_finite=bool(finite[a]),
            selected_join_state=chosen_p[h].tolist(), selected_join_previous=chosen_u[h-1].tolist(),
            selected_end_state=chosen_p[-1].tolist(),
            checked_intervals=len(chosen_u)+1,
            static=float(selected_margins[:, 0].min()), full=float(selected_margins.min()))
        result = dict(control=chosen_u[0].copy(), controls=chosen_u, path=chosen_p,
            scope=mode+'_finite', finite=True, immediate_valid=True,
            static=float(selected_margins[:, 0].min()), full=float(selected_margins.min()),
            immediate=float(selected_margins[:9].min()), chosen=a, branches=int(eligible.size))
    else:
        # Do not invent a new aggressive fallback when the longer check is
        # empty. Keep the exact preserved behaviour and report its own scope.
        result = reference_feedback(safety, state, current, belief)
        result['scope'] = mode+'_reference_fallback_'+result['scope']
        detail.update(reference_fallback=True, reference_finite=bool(result['finite']),
            checked_intervals=len(result['controls'])+1)
    safety._chain_context = dict(tick=int(belief.tick), state=state.copy(), current=current.copy(),
                                mode=mode, parameters=parameters, feedback=detail)
    result.update(compute_ms=1000*(perf_counter()-began), chain=detail)
    return result


def checked(original, safety, path, controls, belief):
    result = original(safety, path, controls, belief)
    context = safety._chain_context
    assert context['tick'] == belief.tick
    assert np.max(np.abs(context['state']-path[0])) < 1e-8
    if context['mode'] == 'expanded_library':
        return result
    h = context['parameters']['moving_prefix_ticks']
    assert len(controls) >= h and len(path) >= h+2
    # The recheck path has current state, committed interval, then the
    # planner's controls; its first h controls start at path[1].
    pack = composed(safety, context['state'], context['current'], belief,
                    np.asarray(path)[1:h+2, None], np.asarray(controls)[:h, None])
    passed = bool(pack['finite'][0].any())
    result.update(finite=bool(result['finite'] and passed),
        immediate_valid=bool(result['immediate_valid'] and passed),
        chain_passed=passed, chain_candidates=int(pack['finite'].sum()),
        chain_best_margin=float(np.max(np.where(pack['rest'], pack['full'], -np.inf))),
        chain_planner_prefix_ticks=h, chain_suffix_families=len(NAMES),
        chain_full_horizon_ticks=len(pack['whole'])-1)
    return result


@contextmanager
def hooks(mode, parameters):
    import src.stage4a_verification.controlled_clock as clock
    old_feedback, old_checked = clock.feedback, clock.checked
    clock.feedback = lambda s, x, u, b: feedback(s, x, u, b, mode, parameters)
    clock.checked = lambda s, p, u, b: checked(old_checked, s, p, u, b)
    try:
        yield
    finally:
        clock.feedback, clock.checked = old_feedback, old_checked


class WindowChainEnv(LocalEnv):
    mechanism = 'switch_family_chain'
    parameters = None
    parity_ticks = ()

    def decide(self, observation):
        if self.mechanism == 'original_feedback':
            return super().decide(observation)
        with hooks(self.mechanism, self.parameters):
            control, timing = super().decide(observation)
        detail = self.safety._chain_context['feedback']
        timing['window_chain'] = detail
        accepted = timing['planner_accepted']
        recheck = timing.get('switch_recheck', {})
        timing['scheduled_chain_passed'] = bool(not timing['executor_deadline_miss'] and
            (recheck.get('chain_passed', False) if accepted else detail['composition_finite']))
        if self.tick in self.parity_ticks:
            before = perf_counter()
            lead = prediction(self.ego, [self.current], self.cfg)[-1]
            p, u = bank(self.safety, lead[None], self.current[None])
            old_p, old_u = backup_paths(self.safety, lead[None], self.current[None])
            state_error = float(np.max(np.abs(p[:, :, :7]-old_p)))
            control_error = float(np.max(np.abs(u[:, :, :7]-old_u)))
            assert state_error < 1e-8 and control_error < 1e-8
            timing['chain_bank_parity'] = dict(state_error=state_error, control_error=control_error,
                                               checks=7, excluded_ms=1000*(perf_counter()-before))
        return control, timing
