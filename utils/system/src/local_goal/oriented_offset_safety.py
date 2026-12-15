"""Finite rectangle/occupancy separation with a rotation-aware time enclosure."""
import numpy as np

from src.stage2b.motion import rectangle_circle_gaps
from .conditional_offset_belief import (ConditionalOffsetFilter, ConditionalOffsetMixin,
                                         MEASUREMENT_TOLERANCE)
from .fresh_current_contract import FreshCurrentContractEnv
from .rolling_static_env import StaticRollingEnv


def dynamic_margins(paths, occupancy, origin_tick, cfg, offset_radius):
    paths = np.asarray(paths)
    length, width = cfg['vehicle_length'], cfg['vehicle_width']
    radius = .5 * np.hypot(length, width)
    speed = paths[:, :, 3].max(axis=0)
    target_speed = cfg['target_grid'] * np.sqrt(2) / (cfg['target_period_steps'] * cfg['dt'])
    # Distance to a moving oriented rectangle changes by at most translation
    # plus its circumradius times angular displacement. Both ego and target
    # motions are enclosed over the half interval between verification samples.
    enclosure = (speed * (1 + radius * cfg['kmax']) + target_speed) * cfg['dt'] / 2
    inflation = cfg['target_radius'] + offset_radius + cfg['safety_margin']
    result = np.full(paths.shape[:2], 100.)
    for index, states in enumerate(paths):
        tree = occupancy.tree(origin_tick + index)
        if tree is None:
            continue
        minimum = np.full(len(states), np.inf)
        for start in range(0, len(tree.data), 2048):
            points = tree.data[start:start + 2048]
            gap = rectangle_circle_gaps(states[:, None], points[None], inflation, length, width)
            minimum = np.minimum(minimum, gap.min(axis=1))
        result[index] = minimum - enclosure
    return result


class OrientedOffsetFilter(ConditionalOffsetFilter):
    def adjusted(self, paths, origin_tick):
        margins = super().adjusted(paths, origin_tick)
        if self.occupancy.joint_edges is not None:
            margins[:, :, 1] = dynamic_margins(paths, self.occupancy, origin_tick,
                                               self.cfg, MEASUREMENT_TOLERANCE)
        return margins


class OrientedOffsetMixin(ConditionalOffsetMixin):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.safety.__class__ = OrientedOffsetFilter
        return result


class OrientedRollingEnv(OrientedOffsetMixin, StaticRollingEnv):
    pass


class OrientedContractEnv(OrientedOffsetMixin, FreshCurrentContractEnv):
    pass
