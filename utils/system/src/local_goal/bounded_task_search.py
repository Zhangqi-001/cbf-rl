"""Bound online static search work while retaining actual deadline handling."""
from contextlib import contextmanager

import numpy as np

from .deferred_contract import DeferredContractEnv
from .fresh_current_contract import FreshCurrentContractEnv
from .rolling_static_env import StaticRollingEnv


class FastMap:
    def __init__(self, map_):
        self.map = map_

    def __getattr__(self, name):
        return getattr(self.map, name)

    def clearance(self, points):
        from src.stage3a import native
        if native.lib is None:
            return self.map.clearance(points)
        return native.clearance(self.map, np.atleast_2d(points))


class FastGuide:
    def __init__(self, guide):
        self.guide = guide

    def __getattr__(self, name):
        return getattr(self.guide, name)

    def query(self, poses):
        guide = self.guide
        poses = np.asarray(poses)
        r, nt = guide.resolution, guide.shape[2]
        ix = np.rint(poses[:, 0] / r).astype(int)
        iy = np.rint(poses[:, 1] / r).astype(int)
        it = np.rint((poses[:, 2] + np.pi) * nt / (2 * np.pi)).astype(int) % nt
        offsets = np.asarray([(dx, dy, dt) for dx in [-1, 0, 1]
                              for dy in [-1, 0, 1] for dt in [-1, 0, 1]])
        x, y = ix[:, None] + offsets[:, 0], iy[:, None] + offsets[:, 1]
        t = (it[:, None] + offsets[:, 2]) % nt
        valid = (x >= 0) & (x < guide.shape[0]) & (y >= 0) & (y < guide.shape[1])
        theta = t * 2 * np.pi / nt - np.pi
        angle = abs((theta - poses[:, 2, None] + np.pi) % (2 * np.pi) - np.pi)
        connection = np.hypot(x * r - poses[:, 0, None], y * r - poses[:, 1, None]) + guide.radius * angle
        values = np.full(x.shape, np.inf)
        values[valid] = guide.values[x[valid], y[valid], t[valid]] + connection[valid]
        return values.min(1)


@contextmanager
def bounded_search(maximum_generated_nodes=192):
    from . import nonholonomic_task_path as module
    original = module.plan

    def plan(map_, start, goal, cfg, guide, settings=None, initial_control=None):
        settings = dict(settings or {})
        # Static preparation retains its existing large search. Only online
        # short-budget calls use a declared work cap and accelerated queries.
        online = settings.get('time_limit_s', module.PLANNING['time_limit_s']) <= .1
        if online:
            settings['maximum_nodes'] = min(settings.get('maximum_nodes', module.PLANNING['maximum_nodes']),
                                             maximum_generated_nodes)
            map_, guide = FastMap(map_), FastGuide(guide)
        result = original(map_, start, goal, cfg, guide, settings, initial_control)
        if online:
            result[2].update(bounded_online_search=True,
                             maximum_generated_nodes=maximum_generated_nodes,
                             accelerated_queries=True, real_time_budget_retained=True)
        return result

    module.plan = plan
    try:
        yield
    finally:
        module.plan = original


class BoundedSearchMixin:
    def decide(self, observation):
        with bounded_search():
            return super().decide(observation)


class BoundedRollingEnv(BoundedSearchMixin, StaticRollingEnv):
    pass


class BoundedFreshContractEnv(BoundedSearchMixin, FreshCurrentContractEnv):
    pass


class BoundedDeferredContractEnv(BoundedSearchMixin, DeferredContractEnv):
    pass
