"""Queue-rooted continuous maneuver search under the existing finite verifier.

This module proposes trajectories only. All accepted paths retain the original
source-belief occupancy, footprint inflation, interval enclosure and strict
stopped endpoint. A finite stopped path is not a dynamic invariant set.
"""
from time import perf_counter

import numpy as np

from .occupancy_flow_deadline import paths as flow_paths
from .plan_retention import FinitePlan
from src.stage2b.motion import move_batch
from src.stage2.safety import SCALE
from src.stage3e.execution import feedback, prediction


DEFAULTS = dict(population=192, iterations=4, elite=24, knots=6,
    speed_min=0., speed_max=2., curvature_std=.42, speed_std=.65,
    proposal_seed=194420, terminal_progress_weight=1., tv_weight=.025)


def strict_brake_steps(speed, acceleration, cfg):
    """Count with the executable bounded-speed formula, including roundoff.

    The old Euler braking-count shortcut can miss a positive 1e-17 residual
    after exact arc integration. Do not clamp the plant or relax strict rest.
    """
    speed, acceleration = speed.copy(), acceleration.copy()
    counts = np.zeros(speed.shape, int)
    for _ in range(100):
        active = speed > 0.
        if not active.any():
            return counts
        acceleration = np.maximum(cfg['amin'], acceleration-cfg['a_rate']*cfg['dt'])
        duration = np.full_like(speed, cfg['dt'])
        stop = np.divide(speed, -acceleration, out=np.full_like(speed, np.inf),
            where=acceleration < -1e-15)
        top = np.divide(cfg['vmax']-speed, acceleration, out=np.full_like(speed, np.inf),
            where=acceleration > 1e-15)
        duration = np.maximum(0., np.minimum(duration, np.minimum(stop, top)))
        speed = np.clip(speed+acceleration*duration, 0., cfg['vmax'])
        counts += active
    raise AssertionError('Exact bounded-speed braking did not reach strict rest')


def rollout(view, targets):
    """Targets are speed/curvature knots; pin the real committed first input."""
    c, s = view.cfg, view.safety
    n, k, _ = targets.shape
    horizon = s.steps+1
    x = np.empty((horizon+1, n, 4))
    u = np.empty((horizon, n, 2))
    x[0] = view.ego
    u[0] = view.current
    x[1] = move_batch(x[0], u[0], c['dt'], c['vmax'])
    rate = np.asarray([c['a_rate'], c['k_rate']])*c['dt']
    braking = np.zeros(n, bool)
    for t in range(1, horizon):
        index = min(k-1, (t-1)*k//s.steps)
        desired = np.column_stack([1.8*(targets[:, index, 0]-x[t, :, 3]),
            targets[:, index, 1]])
        last = u[t-1]
        lo = np.maximum([c['amin'], -c['kmax']], last-rate)
        hi = np.minimum([c['amax'], c['kmax']], last+rate)
        action = np.clip(desired, lo, hi)
        after = move_batch(x[t], action, c['dt'], c['vmax'])
        remaining = horizon-t-1
        if remaining < 20:
            braking |= strict_brake_steps(after[:, 3], action[:, 0], c) > remaining
        brake = np.clip([c['amin'], 0.], lo, hi)
        u[t] = np.where(braking[:, None], brake, action)
        x[t+1] = move_batch(x[t], u[t], c['dt'], c['vmax'])
    if not ((x[-1, :, 3] == 0.).all() and (u[-1, :, 0] <= 0.).all()):
        bad = (x[-1, :, 3] != 0.) | (u[-1, :, 0] > 0.)
        raise AssertionError(dict(final_speeds=x[-1, bad, 3].tolist(),
            final_accelerations=u[-1, bad, 0].tolist(),
            preceding_speeds=x[-2, bad, 3].tolist(), braking=braking[bad].tolist()))
    assert (abs(np.diff(u, axis=0))-rate).max() < 1e-8
    return x, u


def assess(view, x, u, settings):
    margins = view.safety.adjusted(x, view.tick)
    full = margins.min(axis=(0, 2))
    finite = np.isfinite(margins).all(axis=(0, 2)) & (full >= -1e-6)
    finite &= (x[-1, :, 3] == 0.) & (u[-1, :, 0] <= 0.)
    route = view.navigator.distance(x[-1, :, :2])
    if not np.isfinite(route).all():
        route = np.linalg.norm(x[-1, :, :2]-view.safety.goal, axis=1)
    tv = np.linalg.norm(np.diff(u/SCALE, axis=0), axis=2).sum(axis=0)
    task = settings['terminal_progress_weight']*route+settings['tv_weight']*tv
    negative = np.minimum(margins, 0.)
    penalty = 1e4*np.minimum(full, 0.)**2+1e3*(negative**2).mean(axis=(0, 2))
    # Feasible trajectories dominate infeasible ones, regardless of task cost.
    cost = task+penalty+np.where(finite, 0., 1e3)
    return dict(margins=margins, full=full, finite=finite, task=task,
        cost=cost, route=route, tv=tv)


def seed_knots(view, x, u, k):
    knots = np.empty((x.shape[1], k, 2))
    for j in range(k):
        t = min(len(u)-1, 1+j*(len(u)-1)//k)
        knots[:, j, 0] = np.clip(x[t, :, 3]+u[t, :, 0]/1.8, 0., view.cfg['vmax'])
        knots[:, j, 1] = u[t, :, 1]
    return knots


def propose(view, settings=None):
    settings = dict(DEFAULTS, **(settings or {}))
    assert not any(hasattr(view, k) for k in ['target', 'hidden_exists', 'script', 'truth_rng'])
    began = perf_counter()
    view.safety.prepare(view.belief, view.map)
    ref = feedback(view.safety, view.ego, view.current, view.belief)
    fp = flow_paths(view)
    x = np.concatenate([np.concatenate([view.ego[None], ref['path']])[:, None], fp['states']], axis=1)
    u = np.concatenate([np.concatenate([view.current[None], ref['controls']])[:, None], fp['controls']], axis=1)
    base = assess(view, x, u, settings)
    k, n = settings['knots'], settings['population']
    initial = seed_knots(view, x, u, k)
    rng = np.random.default_rng(settings['proposal_seed']+int(view.tick))
    order = np.argsort(base['cost'], kind='stable')
    mean = initial[order[0]].copy()
    std = np.tile([settings['speed_std'], settings['curvature_std']], (k, 1))
    archive_x, archive_u, archive_cost = [x], [u], [base['cost']]
    history = []
    for iteration in range(settings['iterations']):
        targets = mean[None]+rng.normal(size=(n, k, 2))*std[None]
        # Keep every original family and the previous best distribution mean.
        targets[:len(initial)] = initial
        targets[len(initial)] = mean
        targets[:, :, 0] = np.clip(targets[:, :, 0], settings['speed_min'], settings['speed_max'])
        targets[:, :, 1] = np.clip(targets[:, :, 1], -view.cfg['kmax'], view.cfg['kmax'])
        xx, uu = rollout(view, targets)
        a = assess(view, xx, uu, settings)
        best = np.argsort(a['cost'], kind='stable')[:settings['elite']]
        mean = targets[best].mean(axis=0)
        std = np.maximum(targets[best].std(axis=0), [.08, .04])
        archive_x.append(xx)
        archive_u.append(uu)
        archive_cost.append(a['cost'])
        history.append(dict(iteration=iteration, finite=int(a['finite'].sum()),
            best_full=float(a['full'].max()), best_cost=float(a['cost'].min())))
    whole, inputs = np.concatenate(archive_x, axis=1), np.concatenate(archive_u, axis=1)
    costs = np.concatenate(archive_cost)
    index = int(np.argmin(costs))
    selected_x, selected_u = whole[:, index], inputs[:, index]
    chosen = assess(view, selected_x[:, None], selected_u[:, None], settings)
    plan = None
    if chosen['finite'][0]:
        plan = FinitePlan(view.tick, selected_x.copy(), selected_u.copy(),
            'queue_viability_search', 'continuous_knots', 'exact_latest_brake')
    detail = dict(source_tick=view.tick, candidates=len(costs),
        reference_finite=ref['finite'], reference_full=ref['full'],
        original_flow_finite=int(fp['finite'].sum()),
        selected_index=index, selected_original=index < len(base['cost']),
        full=float(chosen['full'][0]), task_cost=float(chosen['task'][0]),
        end_route=float(chosen['route'][0]), proposed=plan is not None,
        original_best_task=None if not base['finite'].any() else float(base['task'][base['finite']].min()),
        iterations=history, horizon_intervals=len(inputs),
        measured_proposal_ms=1000*(perf_counter()-began),
        online_hidden_truth_used=False, future_observations_used=False,
        full_source_occupancy=True, persistent_certified=False)
    return plan, detail
