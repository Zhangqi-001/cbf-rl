"""Retain graph-edge/constant-offset correlations from received detections."""
import hashlib

import numpy as np
from scipy.spatial import cKDTree

from src.unstructured_v1.belief import HiddenOccupancy
from src.stage3d.occupancy import CachedOccupancy
from src.stage4a.cache import CachedFilter
from .fresh_current_contract import FreshCurrentContractEnv
from .rolling_static_env import StaticRollingEnv


MEASUREMENT_TOLERANCE = 1e-7


def expand_pairs(graph, edges, offsets, max_turn):
    if not len(edges):
        return np.empty(0, int), np.empty((0, 2))
    children, displacement = [], []
    unique_offsets, groups = np.unique(offsets, axis=0, return_inverse=True)
    for index, offset in enumerate(unique_offsets):
        following = graph.turn_successors(edges[groups == index], max_turn)
        children.append(following)
        displacement.append(np.repeat(offset[None], len(following), axis=0))
    joint = np.c_[np.concatenate(children), np.concatenate(displacement)]
    joint = np.unique(joint, axis=0)
    return joint[:, 0].astype(int), joint[:, 1:]


class ConditionalOffsetBelief(HiddenOccupancy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.joint_edges = None
        self.joint_offsets = None
        self.detection_updates = 0

    def transition(self, tick):
        if self.joint_edges is not None and tick > self.tick and tick % self.cfg['target_period_steps'] == 0:
            self.joint_edges, self.joint_offsets = expand_pairs(
                self.graph, self.joint_edges, self.joint_offsets,
                np.deg2rad(self.cfg['target_max_turn_deg']))
        super().transition(tick)
        if self.joint_edges is not None:
            self.active = np.unique(self.joint_edges)

    def observe(self, origin, detection):
        update = super().observe(origin, detection)
        assert self.mode != 'proposed', 'Persistent unlocalized memory needs its own joint hypotheses.'
        if self.joint_edges is None:
            if detection is None:
                return update
            self.joint_edges = self.active.copy()
            self.joint_offsets = np.asarray(detection) - self.graph.positions(self.joint_edges, self.phase())
            assert (np.linalg.norm(self.joint_offsets, axis=1) <= self.cfg['initial_cell_radius'] + MEASUREMENT_TOLERANCE).all()
        else:
            points = self.graph.positions(self.joint_edges, self.phase()) + self.joint_offsets
            if detection is None:
                # A hypothesis is removed only if its entire tolerance disk
                # would have been visible, using the known sensing geometry.
                keep = ~self.graph.map.wholly_visible(origin, points, MEASUREMENT_TOLERANCE,
                                                       self.cfg['sensor_range'])
            else:
                keep = np.linalg.norm(points - np.asarray(detection), axis=1) <= MEASUREMENT_TOLERANCE
            self.joint_edges, self.joint_offsets = self.joint_edges[keep], self.joint_offsets[keep]
        if detection is not None:
            assert len(self.joint_edges), 'Received detection is inconsistent with the declared constant-offset model.'
            self.detection_updates += 1
        self.active = np.unique(self.joint_edges)
        update.update(new_count=len(self.active), conditional_hypotheses=len(self.joint_edges),
                      localized_offset_radius=MEASUREMENT_TOLERANCE,
                      received_detection_used=detection is not None,
                      fixed_offset_correlation_preserved=True)
        return update

    def predicted_pairs(self, tick):
        assert self.joint_edges is not None and tick >= self.tick
        edges, offsets = self.joint_edges.copy(), self.joint_offsets.copy()
        period = self.cfg['target_period_steps']
        for _ in range(int(tick) // period - self.tick // period):
            edges, offsets = expand_pairs(self.graph, edges, offsets,
                                          np.deg2rad(self.cfg['target_max_turn_deg']))
        return edges, offsets

    def future(self, tau):
        if self.joint_edges is None:
            return super().future(tau)
        absolute = self.tick + tau / self.cfg['dt']
        edges, offsets = self.predicted_pairs(int(np.floor(absolute + 1e-8)))
        phase = absolute % self.cfg['target_period_steps'] / self.cfg['target_period_steps']
        return np.unique(np.round(self.graph.positions(edges, phase) + offsets, 8), axis=0)

    def covers(self, point):
        if self.joint_edges is None:
            return super().covers(point)
        points = self.graph.positions(self.joint_edges, self.phase()) + self.joint_offsets
        return bool(len(points) and np.linalg.norm(points - point, axis=1).min() <= MEASUREMENT_TOLERANCE)


class ConditionalOffsetOccupancy(CachedOccupancy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.joint_edges = None
        self.joint_offsets = None
        self.joint_signature = None

    def update(self, belief):
        edges = getattr(belief, 'joint_edges', None)
        if edges is None:
            self.joint_edges, self.joint_offsets = None, None
            return super().update(belief)
        signature = hashlib.sha256(edges.tobytes() + belief.joint_offsets.tobytes() + str(belief.tick).encode()).hexdigest()
        if signature == self.joint_signature:
            return
        self.joint_signature = signature
        self.tick, self.active = int(belief.tick), belief.active.copy()
        self.joint_edges, self.joint_offsets = edges.copy(), belief.joint_offsets.copy()
        self.cache, self.relative_trees = {}, {}
        self.version = signature[:16]
        self.audit = dict(origin_tick=self.tick, active_edges=len(self.active),
                          conditional_hypotheses=len(edges), prediction_version=self.version,
                          received_detection_updates=belief.detection_updates,
                          hidden_truth_used=False, fixed_offset_correlation_preserved=True)

    def pairs(self, tick):
        switches = int(tick) // self.cfg['target_period_steps'] - self.tick // self.cfg['target_period_steps']
        assert switches >= 0
        key = ('conditional_pairs', switches)
        if key not in self.cache:
            edges, offsets = self.joint_edges.copy(), self.joint_offsets.copy()
            for _ in range(switches):
                edges, offsets = expand_pairs(self.graph, edges, offsets,
                                              np.deg2rad(self.cfg['target_max_turn_deg']))
            self.cache[key] = edges, offsets
        return self.cache[key]

    def tree(self, tick):
        if self.joint_edges is None:
            return super().tree(tick)
        tick = int(tick)
        key = ('conditional_tree', tick)
        if key not in self.cache:
            edges, offsets = self.pairs(tick)
            phase = tick % self.cfg['target_period_steps'] / self.cfg['target_period_steps']
            points = self.graph.positions(edges, phase) + offsets
            self.cache[key] = cKDTree(points) if len(points) else None
        return self.cache[key]


class ConditionalOffsetFilter(CachedFilter):
    def prepare(self, belief, map_):
        if not isinstance(self.occupancy, ConditionalOffsetOccupancy):
            self.occupancy = ConditionalOffsetOccupancy(belief.graph, self.cfg)
        return super().prepare(belief, map_)

    def adjusted(self, paths, origin_tick):
        margins = super().adjusted(paths, origin_tick)
        if self.occupancy.joint_edges is not None:
            # Each localized hypothesis already includes its measured offset.
            # Retain a numerical tolerance; avoid adding the initial offset disk
            # a second time. Static and intersample enclosures are unchanged.
            margins[:, :, 1] += np.where(margins[:, :, 1] < 90.,
                                          self.cfg['initial_cell_radius'] - MEASUREMENT_TOLERANCE, 0.)
        return margins


class ConditionalOffsetMixin:
    def reset(self, **kwargs):
        from src.unstructured_v1 import env as module
        original = module.HiddenOccupancy
        module.HiddenOccupancy = ConditionalOffsetBelief
        try:
            result = super().reset(**kwargs)
        finally:
            module.HiddenOccupancy = original
        self.safety.__class__ = ConditionalOffsetFilter
        self.safety.occupancy = None
        return result


class ConditionalRollingEnv(ConditionalOffsetMixin, StaticRollingEnv):
    pass


class ConditionalContractEnv(ConditionalOffsetMixin, FreshCurrentContractEnv):
    pass
