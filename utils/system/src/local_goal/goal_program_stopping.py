"""Exact, input-rate-limited stopping remainders for proposed dispatch inputs."""
import numpy as np

from .path_braking_recourse import PrefixPlan
from src.stage2b.motion import move_batch


class StoppingWitness(PrefixPlan):
    def verify(self, safety, state, current, belief):
        detail, path, inputs = super().verify(safety, state, current, belief)
        detail.update(strict_rest=bool(detail['valid'] and path[-1, 3] == 0. and inputs[-1, 0] <= 0.),
            finite_scope='exact_stopping_remainder', persistent_certified=False)
        return detail, path, inputs


def witnesses(safety, state, current, belief, next_inputs):
    cfg = safety.cfg
    commands = np.asarray(next_inputs, dtype=float)
    count = len(commands)
    commands = np.repeat(commands, 2, axis=0)
    n, horizon = len(commands), 47
    states, controls = np.empty((horizon + 1, n, 4)), np.empty((horizon, n, 2))
    states[0] = state
    controls[0] = current
    controls[1] = commands
    rates = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
    allowed = (abs(commands - current) <= rates + 1e-8).all(1)
    allowed &= (commands[:, 0] >= cfg['amin'] - 1e-8) & (commands[:, 0] <= cfg['amax'] + 1e-8)
    allowed &= abs(commands[:, 1]) <= cfg['kmax'] + 1e-8
    states[1] = move_batch(states[0], controls[0], cfg['dt'], cfg['vmax'])
    states[2] = move_batch(states[1], controls[1], cfg['dt'], cfg['vmax'])
    curvature = np.where(np.arange(n) % 2 == 0, 0., commands[:, 1])
    for tick in range(2, horizon):
        controls[tick, :, 0] = np.maximum(cfg['amin'], controls[tick - 1, :, 0] - rates[0])
        controls[tick, :, 1] = np.clip(curvature,
            controls[tick - 1, :, 1] - rates[1], controls[tick - 1, :, 1] + rates[1])
        states[tick + 1] = move_batch(states[tick], controls[tick], cfg['dt'], cfg['vmax'])
    stopped = (states[2:, :, 3] == 0.) & (controls[1:, :, 0] <= 0.)
    stop = 2 + stopped.argmax(0)
    allowed &= stopped.any(0) & (stop + 1 < len(states))
    margins = safety.adjusted(states, belief.tick)
    through_rest = np.arange(len(states))[:, None] <= stop[None] + 1
    checked = np.where(through_rest[:, :, None], margins, np.inf)
    good = allowed & np.where(through_rest[:, :, None], np.isfinite(margins), True).all(axis=(0, 2))
    good &= checked.min(axis=(0, 2)) >= -1e-6
    output = []
    for j in range(count):
        ids = np.flatnonzero(good[2 * j:2 * j + 2]) + 2 * j
        if not len(ids):
            output.append(None)
            continue
        k = int(ids[np.argmax(checked[:, ids].min(axis=(0, 2)))])
        end = int(stop[k]) + 1
        output.append(StoppingWitness(belief.tick, states[:end + 1, k], controls[:end, k],
            'goal_program_stopping_witness', str(k % 2)))
    return output
