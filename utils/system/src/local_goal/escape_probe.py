"""Bounded low-speed primitive coverage, using unchanged finite safety checks.

This is a diagnostic bank, not a complete reachability solver or online policy.
No hidden target, rollout observation, or future delay is read here.
"""
import copy

import numpy as np

from .intervention import committed
from .window_chain import initialize
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction


PRIMITIVES = [(v, k) for v in (.35, .65, 1.2, 1.6)
              for k in (-.65, -.325, 0., .325, .65)] + [(0., 0.)]


def primitives(safety, states, previous):
    c = safety.cfg
    states, previous = np.atleast_2d(states), np.atleast_2d(previous)
    n, m = len(states), len(PRIMITIVES)
    path = np.empty((safety.steps+1, n, m, 4))
    controls = np.empty((safety.steps, n, m, 2))
    path[0] = states[:, None]
    last = np.repeat(previous[:, None], m, axis=1)
    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
    for tick in range(safety.steps):
        desired = np.tile([c['amin'], 0.], (n, m, 1))
        if tick < safety.brake_tick:
            desired[..., 0] = 1.8*(np.array(PRIMITIVES)[:, 0]-path[tick, ..., 3])
            desired[..., 1] = np.array(PRIMITIVES)[:, 1]
        controls[tick] = np.clip(desired,
            np.maximum([c['amin'], -c['kmax']], last-rate),
            np.minimum([c['amax'], c['kmax']], last+rate))
        path[tick+1] = move_batch(path[tick], controls[tick], c['dt'], c['vmax'])
        last = controls[tick]
    return path, controls


def expanded_bank(env):
    safety = copy.deepcopy(env.safety, {id(env.map): env.map, id(env.navigator): env.navigator})
    initialize(safety, env.ego, env.belief, env.parameters)
    current = committed(env)
    lead = prediction(env.ego, [current], env.cfg)[-1]
    path, controls = primitives(safety, lead[None], current[None])
    path, controls = path[:, 0], controls[:, 0]
    h, m = env.parameters['moving_prefix_ticks'], len(PRIMITIVES)
    suffix, suffix_inputs = primitives(safety, path[h], controls[h-1])
    whole = np.concatenate([
        np.broadcast_to(env.ego, (1, m, m, 4)),
        np.repeat(path[:h+1, :, None], m, axis=2), suffix[1:]])
    inputs = np.concatenate([
        np.broadcast_to(current, (1, m, m, 2)),
        np.repeat(controls[:h, :, None], m, axis=2), suffix_inputs])
    margins = safety.adjusted(whole.reshape(len(whole), -1, 4), env.belief.tick)
    margins = margins.reshape(len(whole), m, m, 2)
    rest = (whole[-1, ..., 3] == 0.) & (inputs[-1, ..., 0] <= 0.)
    finite = (margins.min(axis=(0, 3)) >= -1e-6) & rest
    return dict(whole=whole, controls=inputs, margins=margins, finite=finite, rest=rest)
