"""Generate the same stopped flow contracts without discarded verification work."""
from time import perf_counter

import numpy as np

from . import occupancy_flow as base
from .flow_arithmetic import brake_steps, move_batch
from .plan_retention import FinitePlan
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction


def paths(view):
    began = perf_counter()
    c, safety = view.cfg, view.safety
    safety.prepare(view.belief, view.map)
    n = len(base.NAMES)
    lead = prediction(view.ego, [view.current], c)[-1]
    moving = np.empty((safety.steps + 1, n, 4))
    inputs_moving = np.empty((safety.steps, n, 2))
    moving[0] = lead
    previous = np.repeat(view.current[None], n, axis=0)
    rate = np.asarray([c['a_rate'], c['k_rate']]) * c['dt']
    enclosure = safety.radius + c['target_radius'] + c['initial_cell_radius'] + c['safety_margin']
    for t in range(safety.steps):
        state = moving[t]
        waypoint = safety.navigator.waypoints[safety.navigator.nearest(state[:, :2])]
        relative = waypoint - state[:, :2]
        goal = relative / np.maximum(np.linalg.norm(relative, axis=1, keepdims=True), 1e-9)
        field = goal.copy()
        for look, begin in [(0, 0), (5, 9)]:
            tree = safety.occupancy.tree(view.tick + 1 + t + look)
            if tree is None:
                continue
            ids = np.arange(begin, begin + 9)
            distance, host = tree.query(state[ids, :2])
            normal = (state[ids, :2] - tree.data[host]) / np.maximum(distance[:, None], 1e-9)
            normal[distance < 1e-9] = goal[ids][distance < 1e-9]
            weight = np.clip((enclosure + 2. - distance) / 2., 0., 1.)
            for family, sign in enumerate([-1, 1, 0]):
                local = slice(3 * family, 3 * family + 3)
                indices = ids[local]
                if sign:
                    tangent = sign * np.c_[-normal[local, 1], normal[local, 0]]
                    avoid = tangent + np.maximum(0., enclosure + .5 - distance[local])[:, None] * normal[local]
                else:
                    avoid = normal[local]
                w = weight[local, None]
                field[indices] = (1 - w) * goal[indices] + w * avoid
        angle = np.arctan2(field[:, 1], field[:, 0])
        error = (angle - state[:, 2] + np.pi) % (2 * np.pi) - np.pi
        desired = np.c_[np.clip(1.8 * (np.tile(base.SPEEDS, len(base.FAMILIES)) - state[:, 3]), c['amin'], c['amax']),
                        np.clip(2 * np.sin(error) / 1.8, -c['kmax'], c['kmax'])]
        inputs_moving[t] = np.clip(desired, np.maximum([c['amin'], -c['kmax']], previous - rate),
                                  np.minimum([c['amax'], c['kmax']], previous + rate))
        moving[t + 1] = move_batch(state, inputs_moving[t], c['dt'], c['vmax'])
        previous = inputs_moving[t]
    states = np.empty((safety.steps + 2, n, 4))
    controls = np.empty((safety.steps + 1, n, 2))
    states[0] = view.ego
    states[1] = lead
    controls[0] = view.current
    braking = np.zeros(n, bool)
    switches = np.full(n, -1, int)
    for t in range(safety.steps):
        previous, proposed = controls[t], inputs_moving[t]
        after = move_batch(states[t + 1], proposed, c['dt'], c['vmax'])
        remaining = safety.steps - t - 1
        must_brake = brake_steps(after[:, 3], proposed[:, 0], c) > remaining
        switches[~braking & must_brake] = t
        braking |= must_brake
        brake = np.clip(np.tile([c['amin'], 0.], (n, 1)),
                        np.maximum([c['amin'], -c['kmax']], previous - rate),
                        np.minimum([c['amax'], c['kmax']], previous + rate))
        controls[t + 1] = np.where(braking[:, None], brake, proposed)
        states[t + 2] = move_batch(states[t + 1], controls[t + 1], c['dt'], c['vmax'])
    assert (states[-1, :, 3] == 0.).all() and (controls[-1, :, 0] <= 0.).all()
    assert (abs(np.diff(controls, axis=0)) - rate).max() <= 1e-8
    margins = safety.adjusted(states, view.tick)
    full = margins.min(axis=(0, 2))
    finite = np.isfinite(margins).all(axis=(0, 2)) & (full >= -1e-6)
    cost = safety.navigator.distance(states[13, :, :2])
    cost += .15 * np.linalg.norm((controls[1] - view.current) / SCALE, axis=1)
    return dict(states=states, controls=controls, margins=margins, full=full, finite=finite,
                cost=cost, names=base.NAMES, brake_switch_offsets=switches,
                original_brake_offset=safety.brake_tick, original_horizon_intervals=len(controls),
                measured_generation_ms=1000 * (perf_counter() - began))


def propose(view):
    pack = paths(view)
    choices = np.flatnonzero(pack['finite'])
    selected = None if not len(choices) else int(min(choices, key=lambda i: (pack['cost'][i], -pack['full'][i], int(i))))
    plan = None
    if selected is not None:
        plan = FinitePlan(view.tick, pack['states'][:, selected].copy(), pack['controls'][:, selected].copy(),
                          'occupancy_flow_deadline', base.NAMES[selected], 'exact_deadline_brake')
    detail = dict(source_tick=view.tick, candidates=len(base.NAMES), finite_candidates=int(pack['finite'].sum()),
                  selected_index=selected, selected_family=None if selected is None else base.NAMES[selected],
                  best_full_margin=float(pack['full'].max()), full_margins=pack['full'].tolist(),
                  static_margins=pack['margins'][:, :, 0].min(0).tolist(),
                  measured_generation_ms=pack['measured_generation_ms'],
                  brake_switch_offsets=pack['brake_switch_offsets'].tolist(),
                  original_brake_offset=pack['original_brake_offset'],
                  original_horizon_intervals=pack['original_horizon_intervals'],
                  full_source_occupancy=True, hypothetical_support_pruning=False,
                  persistent_certified=False, exact_flow_work_reuse=True)
    return plan, detail, pack


class ExactFlowMixin:
    def propose_flow(self, view):
        from . import portable_flow
        previous = portable_flow.propose
        portable_flow.propose = propose
        try:
            return super().propose_flow(view)
        finally:
            portable_flow.propose = previous


from .anticipatory_contract import AnticipatoryContractEnv
from .fresh_current_contract import FreshCurrentContractEnv
from .rolling_static_env import StaticRollingEnv


class ExactFlowRollingEnv(ExactFlowMixin, StaticRollingEnv):
    pass


class ExactFlowFreshEnv(ExactFlowMixin, FreshCurrentContractEnv):
    pass


class ExactFlowAnticipatoryEnv(ExactFlowMixin, AnticipatoryContractEnv):
    pass
