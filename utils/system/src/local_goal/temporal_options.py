"""Lawful time-indexed route descriptors; the safety executor is unchanged.

The trajectory below is a descriptive surrogate, not a shield rollout or a
certificate. It retains the committed prefix, holds each request for 0.6 s,
then follows its route. The frozen SAC is not rolled out on invented sensors.
"""
import gzip
import hashlib
import json
import pickle

import cloudpickle
import numpy as np

from .route_options import OptionController
from src.stage2b.motion import move_batch
from src.stage3d import native
from src.stage3e.execution import prediction

OFFSETS = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 46])
TOKEN_DIM = 13
DIM = 14 + len(OFFSETS)*TOKEN_DIM


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        default=lambda z: z.tolist() if isinstance(z, np.ndarray) else z.item()).encode()).hexdigest()


def commitment(e):
    """Offline identity: exclude RNG and measured wall times, include truth NOW."""
    return digest(dict(tick=e.tick, ego=e.ego, target=e.target, truth_edge=e.truth_edge,
        truth_offset=e.truth_offset, hidden_exists=e.hidden_exists, current=e.current,
        scheduled=e.scheduled, pending=e.pending, nominal=e.nominal,
        planner_busy_until=e.planner_busy_until, active=e.belief.active,
        detected=e.belief.detected_ever, observation=e.observe_cached,
        option=e.callback.current, hold_until=e.callback.until))


def descriptors(e, packet, requests):
    c = e.cfg
    prefix = np.asarray(packet['prefix'])
    assert len(prefix) == 2 and int(packet['apply_tick'])-int(packet['tick']) == 2
    lead = prediction(packet['state'], prefix, c)
    path = np.empty((47, 3, 4)); path[:3] = lead[:, None]
    inputs = np.zeros((47, 3, 2)); inputs[1:3] = prefix[:, None]
    brake = np.empty((47, 4)); brake[:3] = lead
    previous = np.tile(prefix[-1], (3, 1)); brake_previous = prefix[-1].copy()
    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
    navs = [e.base_navigator, e.base_navigator, e.forecast_route]
    for i in range(2, 46):
        desired = np.empty((3, 2))
        for k, nav in enumerate(navs):
            if i < 8:
                speed = (requests[k, 0]+1)*c['vmax']/2
                desired[k] = [np.clip(1.8*(speed-path[i, k, 3]), c['amin'], c['amax']), requests[k, 1]*c['kmax']]
            else:
                desired[k] = nav.actions(path[i, k:k+1], np.array([1.6]))[0]
        action = np.clip(desired, np.maximum([c['amin'], -c['kmax']], previous-rate),
                         np.minimum([c['amax'], c['kmax']], previous+rate))
        path[i+1] = move_batch(path[i], action, c['dt'], c['vmax'])
        inputs[i+1] = action; previous = action
        bu = np.clip([c['amin'], 0.], np.maximum([c['amin'], -c['kmax']], brake_previous-rate),
                     np.minimum([c['amax'], c['kmax']], brake_previous+rate))
        brake[i+1] = move_batch(brake[i], bu, c['dt'], c['vmax']); brake_previous = bu
    sampled = path[OFFSETS]
    radius = .5*np.hypot(c['vehicle_length'], c['vehicle_width'])
    points = sampled[..., :2].reshape(-1, 2)
    static = (native.clearance(e.map, points) if native.lib is not None else e.map.clearance(points))
    static = static.reshape(len(OFFSETS), 3)-radius-c['safety_margin']
    occupancy = e.forecast_route.occupancy
    occupancy.update(e.belief)
    dynamic = np.full((len(OFFSETS), 3), 6.)
    stopped = np.full(len(OFFSETS), 6.)
    enclosure = radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin']
    for j, offset in enumerate(OFFSETS):
        tree = occupancy.tree(packet['tick']+int(offset))
        if tree is not None:
            dynamic[j] = tree.query(sampled[j, :, :2])[0]-enclosure
            stopped[j] = tree.query(brake[offset, :2])[0]-enclosure
    th = packet['state'][2]
    relative = sampled[..., :2]-packet['state'][:2]
    body = np.stack([np.cos(th)*relative[..., 0]+np.sin(th)*relative[..., 1],
                     -np.sin(th)*relative[..., 0]+np.cos(th)*relative[..., 1]], -1)/8.
    heading = sampled[..., 2]-th
    route_distance = e.base_navigator.distance(points).reshape(len(OFFSETS), 3)/35.
    wp = np.stack([nav.waypoints[nav.nearest(sampled[:, k, :2])] - sampled[:, k, :2]
                   for k, nav in enumerate(navs)], 1)
    body_wp = np.stack([np.cos(th)*wp[..., 0]+np.sin(th)*wp[..., 1],
                        -np.sin(th)*wp[..., 0]+np.cos(th)*wp[..., 1]], -1)/3.
    tokens = np.concatenate([body, np.sin(heading)[..., None], np.cos(heading)[..., None],
        sampled[..., 3:4]/c['vmax'], inputs[OFFSETS]/[3.5, 1.3], static[..., None]/3.,
        dynamic[..., None]/6., np.broadcast_to(stopped[:, None, None]/6., (len(OFFSETS), 3, 1)),
        route_distance[..., None], body_wp], -1)
    assert tokens.shape == (len(OFFSETS), 3, TOKEN_DIM)
    return np.clip(tokens.transpose(1, 0, 2).reshape(3, -1), -1, 1).astype(np.float32)


class TemporalController(OptionController):
    def candidates(self, packet):
        x, d, requests = super().candidates(packet)
        return x, np.concatenate([d, descriptors(self.env, packet, requests)], 1), requests

    def __call__(self, packet, planner):
        # Full descriptors are retained at the first dispatch of each branch;
        # the remaining physical records retain requests, choices and timings.
        self.record_features = self.record_features and not self.decisions
        return super().__call__(packet, planner)


class SnapshotPickler(cloudpickle.CloudPickler):
    def __init__(self, stream, base):
        super().__init__(stream, protocol=5)
        self.base = base

    def persistent_id(self, obj):
        return ('frozen_base_sac',) if obj is self.base else None


class SnapshotUnpickler(pickle.Unpickler):
    def __init__(self, stream, base):
        super().__init__(stream)
        self.base = base

    def persistent_load(self, pid):
        if pid == ('frozen_base_sac',):
            return self.base
        raise pickle.UnpicklingError('Unknown snapshot reference')


def save_snapshot(path, e):
    with gzip.open(path, 'wb', compresslevel=3) as stream:
        SnapshotPickler(stream, e.callback.base).dump(e)


def load_snapshot(path, base):
    # Only use this on locally produced trusted research snapshots.
    with gzip.open(path, 'rb') as stream:
        return SnapshotUnpickler(stream, base).load()
