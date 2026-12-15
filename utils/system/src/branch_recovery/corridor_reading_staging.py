"""Rank approaches using all readings predicted from the legal edge support."""

from collections import defaultdict
from copy import copy
from types import SimpleNamespace

import numpy as np

from .corridor_staging import CorridorStagingFilter


def reading_groups(belief, occupancy, poses, observation_tick):
    """Group future application supports by what each prospective pose can see."""
    worlds = getattr(belief, "_worlds", None)
    if worlds is None or len(worlds) != 1:
        return None
    shift, source = worlds[0]
    edges = occupancy.predict_ids(observation_tick)
    tracked = belief._advance(source, belief._observed_tick, observation_tick)
    if not len(edges) or not np.array_equal(edges, tracked):
        return None

    period = belief.cfg["target_period_steps"]
    locations = belief.graph.positions(edges, observation_tick % period / period, shift)
    unique_positions, labels = np.unique(locations, axis=0, return_inverse=True)
    sensor_range = belief.cfg["sensor_range"]
    mapping = belief.graph.map
    forecast = set(occupancy.predict_ids(observation_tick + 1).tolist())
    groups = defaultdict(list)
    for i, pose in enumerate(poses):
        visible = mapping.visible(pose, unique_positions, sensor_range)
        certain = mapping.wholly_visible(pose, unique_positions, belief.tolerance, sensor_range)
        readings = [edges[labels == j] for j in np.flatnonzero(visible)]
        if not certain.all():
            readings.append(edges[~certain[labels]])
        application_sets = set()
        for group in readings:
            active = belief._advance(group, observation_tick, observation_tick + 1)
            if len(active):
                application_sets.add(tuple(active.tolist()))
        # Only use a partition when the assumed visibility outcomes cover the
        # full prediction. This stays a ranking operation.
        represented = {edge for group in application_sets for edge in group}
        if represented != forecast:
            return None
        for group in sorted(application_sets):
            groups[group].append(i)
    return groups


class CorridorReadingStagingFilter(CorridorStagingFilter):
    """Compare the continuation after each possible reading at the next switch."""

    def __init__(self, *args):
        super().__init__(*args)
        self.preview_tick = None
        self.preview_occupancies = {}

    def forecast_stops(self, paths, inputs, tick, offset, onsets, lanes, exit_line):
        application_tick = tick + offset
        groups = reading_groups(self.legal_support, self.occupancy, paths[offset - 1, :, :2], application_tick - 1)
        if not groups:
            return super().forecast_stops(paths, inputs, tick, offset, onsets, lanes, exit_line)

        if self.preview_tick != application_tick:
            self.preview_tick = application_tick
            self.preview_occupancies.clear()
        count = paths.shape[1]
        branches = np.zeros(count, dtype=int)
        exits = np.zeros(count, dtype=int)
        worst_stop = np.full(count, np.inf)
        projected = copy(self)
        following, commands = self.downstream_rollouts(paths, inputs, offset, onsets, lanes)
        for active, ids in groups.items():
            if active not in self.preview_occupancies:
                occupancy = copy(self.occupancy)
                occupancy.tick, occupancy.cache = None, {}
                support = SimpleNamespace(tick=application_tick, active=np.asarray(active, dtype=int))
                occupancy.update(support)
                self.preview_occupancies[active] = occupancy
            projected.occupancy = self.preview_occupancies[active]
            stops, strict = projected.next_stop(paths[:, ids], tick, offset, (following[:, ids], commands[:, ids]))
            branches[ids] += 1
            exits[ids] += strict >= exit_line
            worst_stop[ids] = np.minimum(worst_stop[ids], stops)
        self.approach_counts["corridor_reading_forecasts"] += 1
        self.approach_counts["corridor_reading_egress_forecasts"] += int(exits.any())
        return worst_stop, exits / branches, branches
