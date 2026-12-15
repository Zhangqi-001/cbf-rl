"""Rank currently certified inputs by continuation after an observable motion change."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from src.stage2b.motion import move_batch
from .observation_route import VisibilityConditionalFilter


class ObservationRecourseFilter(VisibilityConditionalFilter):
    """Preview every sparse observation group using a full stop certificate."""

    def __init__(self, *args):
        super().__init__(*args)
        self.recourse_counts = Counter()
        self.recovery_event = None

    def outcomes(self, origins, positions, edges, detected):
        outcomes = []
        radius = self.cfg["initial_cell_radius"]
        distance = self.cfg["sensor_range"]
        # A point measurement from an edge's disk can only match centers
        # within twice the radius. Cover the entire set of measurements
        # with these possibly overlapping support groups.
        differences = positions[:, None] - positions[None, :]
        compatible = (differences**2).sum(axis=2) <= (2*radius+2e-7)**2
        for xy in origins:
            hidden = ~self.map.wholly_visible(xy, positions, radius, distance)
            keys = {edges[hidden].tobytes()} if hidden.any() or not detected else set()
            in_range = np.linalg.norm(xy-positions, axis=1) <= distance+radius+1e-7
            keys.update(edges[row].tobytes() for row in compatible[in_range])
            outcomes.append(tuple(sorted(keys)))
        return outcomes

    def tails(self, pack, ids, lead):
        cfg = self.cfg
        dt = cfg["dt"]
        remaining = pack["path"][lead+1:, ids]
        shifted = np.concatenate((remaining, np.repeat(remaining[-1:], lead+1, axis=0)))
        kept_rest = ((shifted[self.stop_tick:, :, 3] == 0.).all(0)
                     & (pack["controls"][-1, ids, 0] <= 0.))

        # Test a short set of new progress and braking options from the
        # state reached after the already committed input.
        advance = np.array([0, self.brake_tick//2, self.brake_tick])
        n = len(advance)
        path = np.empty((self.steps+1, len(ids)*n, 4))
        path[0] = np.repeat(remaining[0], n, axis=0)
        previous = np.repeat(pack["controls"][lead, ids], n, axis=0)
        limits = dt*np.array([cfg["a_rate"], cfg["k_rate"]])
        speed = np.full(len(previous), cfg["vmax"])
        cut = np.tile(advance, len(ids))
        for k in range(self.steps):
            command = self.navigator.actions(path[k], speed)
            command[:, 0] = np.where(k < cut, command[:, 0], cfg["amin"])
            command[k >= cut, 1] = 0.
            previous = np.clip(command, np.maximum([cfg["amin"], -cfg["kmax"]], previous-limits),
                               np.minimum([cfg["amax"], cfg["kmax"]], previous+limits))
            path[k+1] = move_batch(path[k], previous, dt, cfg["vmax"])
        stopped = (path[self.stop_tick:, :, 3] == 0.).all(0) & (previous[:, 0] <= 0.)
        paths = np.concatenate((shifted[:, :, None],
                                path.reshape(len(path), len(ids), n, 4)), axis=2)
        stopped = np.column_stack((kept_rest, stopped.reshape(len(ids), n)))
        return paths, stopped

    def gains(self, paths, stopped, outcomes, observation_tick, graph):
        cfg = self.cfg
        period = cfg["target_period_steps"]
        dt = cfg["dt"]
        turn = np.deg2rad(cfg["target_max_turn_deg"])
        disk = (self.radius + cfg["target_radius"] + cfg["initial_cell_radius"]
                + cfg["safety_margin"] + cfg["target_grid"]*np.sqrt(2)/(2*period))
        peak = paths[:, :, :, 3].max(0)*dt/2
        gap = self.static_margin(paths[:, :, :, :2]).reshape(paths.shape[:3]).min(0)-peak
        movement = (np.linalg.norm(paths[0, :, :, :2]-self.goal, axis=-1)
                    - np.linalg.norm(paths[-1, :, :, :2]-self.goal, axis=-1))
        tree_cache = {}

        def trees(key):
            if key not in tree_cache:
                edges = np.frombuffer(key, dtype=np.int64)
                horizon = []
                for absolute in range(observation_tick+1, observation_tick+self.steps+2):
                    if not absolute % period:
                        edges = graph.turn_successors(edges, turn)
                    centers = graph.positions(edges, (absolute%period)/period)
                    horizon.append(cKDTree(centers) if len(centers) else None)
                tree_cache[key] = horizon
            return tree_cache[key]

        scores = np.full(len(outcomes), -np.inf)
        for i, groups in enumerate(outcomes):
            if not groups:
                continue
            worst = np.inf
            static_ok = stopped[i] & (gap[i] >= 0.)
            for group in groups:
                eligible = static_ok.copy()
                for k, tree in enumerate(trees(group)):
                    if not eligible.any():
                        break
                    if tree is not None:
                        eligible &= tree.query(paths[k, i, :, :2])[0] >= disk+peak[i]
                if not eligible.any():
                    worst = -np.inf
                    break
                worst = min(worst, float(movement[i, eligible].max()))
            scores[i] = worst
        return scores

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        self.recovery_event = None
        belief = self.legal_support
        if not pack["valid"][original] or not len(belief.active):
            return original, label
        tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        ids = np.flatnonzero(tier & (pack["margin"] >= 0.))
        if len(ids) < 2 or not tier[original]:
            return original, label
        period = self.cfg["target_period_steps"]
        phase = belief.tick%period
        lead = 1 if phase == 0 else period-phase+1
        observation_tick = belief.tick+lead
        if observation_tick+1 >= self.cfg["max_steps"]:
            return original, label
        edges = self.occupancy.predict_ids(observation_tick).astype(np.int64, copy=False)
        positions = belief.graph.positions(edges, (observation_tick%period)/period)
        if not len(edges) or len(np.unique(positions, axis=0)) > 12:
            self.recourse_counts["dense_support_skips"] += 1
            return original, label
        # The original, best progress and greatest safety margin are
        # considered first. Score distinct first inputs only.
        forward = np.linalg.norm(pack["path"][lead, ids, :2]-self.goal, axis=1)
        order = np.r_[original, ids[np.argmin(forward)], ids[np.argmax(pack["margin"][ids])],
                      ids[np.argsort(forward, kind="stable")]]
        choices = []
        seen = set()
        for i in order:
            first = tuple(pack["controls"][0, i].round(8))
            if first not in seen:
                seen.add(first)
                choices.append(i)
                if len(choices) == 4:
                    break
        if len(choices) < 2:
            return original, label
        choices = np.asarray(choices, dtype=int)
        future = self.outcomes(pack["path"][lead, choices, :2], positions, edges, belief.detected_ever)
        if max(map(len, future)) > 12:
            self.recourse_counts["dense_support_skips"] += 1
            return original, label
        paths, stopped = self.tails(pack, choices, lead)
        score = self.gains(paths, stopped, future, observation_tick, belief.graph)
        self.recourse_counts["previewed"] += 1
        self.recourse_counts["original_has_full_recourse"] += int(np.isfinite(score[0]))
        self.recourse_counts["some_has_full_recourse"] += int(np.isfinite(score).any())
        best = int(np.argmax(score))
        if best == 0 or score[best] <= 0.15 or score[best] <= score[0]+0.15:
            return original, label
        selected = choices[best]
        self.recourse_counts["selected"] += 1
        self.recovery_event = dict(selected=True, observation_tick=observation_tick,
                                   application_tick=observation_tick+1,
                                   outcomes=len(future[best]), original_recourse=bool(np.isfinite(score[0])),
                                   worst_gain_m=float(score[best]), margin_m=float(pack["margin"][selected]),
                                   new_input=pack["controls"][0, selected].tolist())
        return selected, "invariant" if pack["invariant_valid"][selected] else "finite_only"
