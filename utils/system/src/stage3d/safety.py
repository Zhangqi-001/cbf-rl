"""Legal absence terminal, information waypoints and matched sampled barriers.

No target truth, existence flag, realized direction or random seed is accessed.
An empty observed support is absorbing only under the original no-entry model.
"""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from src.stage3a.safety import native
from src.stage3c.safety import BackupFilter
from src.stage2b.motion import move_batch
from src.stage2.safety import SCALE
from .occupancy import CachedOccupancy
from .lookout import LookoutRoute
from . import native as fast_native


class DynamicTerminalFilter(BackupFilter):
    def __init__(self, cfg, navigator, goal, method):
        parent_method = 'sac_backup_cbf' if method == 'dynamic_terminal_sampled_cbf' else 'sac_handover_filter'
        super().__init__(cfg, navigator, goal, parent_method)
        self.stage3d_method = method
        self.lookout = None
        self.lookout_point = None
        self.search_enabled = False
        self.visibility_initialization_ms = 0.
        self.last_support_count = None
        self.absence_established_tick = None
        self.qp_cache = {}
        self.lookout_routes = {}
        self.last_lookout_update = None

    def prepare(self, belief, map_):
        self.map = map_
        if self.occupancy is None:
            self.occupancy = CachedOccupancy(belief.graph, self.cfg)
        self.occupancy.update(belief)
        self.trees = {float(t): self.occupancy.tree(belief.tick+i) for i, t in enumerate(self.times)}

    def initialize_lookout(self, belief, state):
        started = perf_counter()
        c = self.cfg
        self.lookout, self.lookout_point = self.navigator, self.goal.copy()
        points = np.array([(x, y) for x in np.arange(1.2, c['world'][0]-1., 1.2)
                           for y in np.arange(1.2, c['world'][1]-1., 1.2)])
        points = points[self.static_margin(points) >= .05]
        points = points[np.isfinite(self.navigator.cost[self.navigator.nearest(points)])]
        self.viewpoints = points
        self.view_visibility = np.array([self.map.wholly_visible(p, belief.graph.nodes, c['initial_cell_radius'], c['sensor_range'])
                                         for p in points])
        self.update_lookout(belief, state)
        self.visibility_initialization_ms = 1000*(perf_counter()-started)

    def update_lookout(self, belief, state):
        if not len(belief.active) or belief.detected_ever:
            return
        points = self.viewpoints
        nodes = np.unique(belief.graph.edges[belief.active, 0])
        fractions = self.view_visibility[:, nodes].mean(axis=1)
        route = self.navigator.distance(points)
        travel = np.linalg.norm(points-state[:2], axis=1)
        # A visibility objective is a proposal only; hard risk still uses the
        # complete current support and never assumed future negative readings.
        eligible = np.flatnonzero(fractions >= fractions.max()-.01)
        chosen = int(eligible[np.argmin(travel[eligible]+.15*route[eligible])])
        if chosen not in self.lookout_routes:
            self.lookout_routes[chosen] = LookoutRoute(self.navigator, points[chosen])
        self.lookout_point = points[chosen]
        self.lookout = self.lookout_routes[chosen]
        self.last_lookout_update = belief.tick

    def prepare_view(self, state, previous, belief, map_):
        self.map = map_
        if self.lookout is None:
            self.initialize_lookout(belief, state)
        elif belief.tick % self.cfg['target_period_steps'] == 0 and self.last_lookout_update != belief.tick:
            self.update_lookout(belief, state)
        self.search_enabled = bool(len(belief.active) and not belief.detected_ever)
        if not len(belief.active) and self.absence_established_tick is None:
            self.absence_established_tick = belief.tick
        p = super().prepare_view(state, previous, belief, map_)
        if 'stage3d_strict_terminal' not in p:
            adjusted = self.adjusted(p['path'], belief.tick)
            stopped = np.all(p['path'][self.stop_tick:, :, 3] == 0., axis=0)
            strict_prefix = adjusted.min(axis=(0, 2)) >= 0.
            p['invariant_valid'] &= strict_prefix & stopped
            p['stage3d_strict_terminal'] = True
            p['search_route'] = self.lookout.distance(p['path'][-1, :, :2])
        return p

    def rollouts(self, state, previous, unused=None):
        path, controls = super().rollouts(state, previous, unused)
        original = self.navigator
        extra_paths, extra_controls = [], []
        c = self.cfg
        try:
            for nav in [original, self.lookout]:
                self.navigator = nav
                if fast_native.lib is not None:
                    other, inputs = fast_native.rollouts(self, state, previous)
                    begin = 2*len(self.policies)
                    other, inputs = other[:, begin:begin+3], inputs[:, begin:begin+3]
                else:
                    other = np.empty((self.steps+1, 3, 4))
                    inputs = np.empty((self.steps, 3, 2))
                    other[0] = state
                    last = np.tile(previous, (3, 1))
                    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
                    for i in range(self.steps):
                        desired = np.tile([c['amin'], 0.], (3, 1))
                        if i < self.brake_tick:
                            point = nav.waypoints[nav.nearest(other[i, :, :2])]
                            rel = point-other[i, :, :2]
                            err = (np.arctan2(rel[:, 1], rel[:, 0])-other[i, :, 2]+np.pi)%(2*np.pi)-np.pi
                            desired[:, 0] = 1.8*(np.array([1.2, 1.6, 2.])-other[i, :, 3])
                            desired[:, 1] = np.clip(2*np.sin(err)/np.maximum(.5, np.linalg.norm(rel, axis=1)), -c['kmax'], c['kmax'])
                        inputs[i] = np.clip(desired, np.maximum([c['amin'], -c['kmax']], last-rate),
                                            np.minimum([c['amax'], c['kmax']], last+rate))
                        other[i+1] = move_batch(other[i], inputs[i], c['dt'], c['vmax'])
                        last = inputs[i]
                extra_paths.append(other)
                extra_controls.append(inputs)
        finally:
            self.navigator = original
        return np.concatenate([path]+extra_paths, axis=1), np.concatenate([controls]+extra_controls, axis=1)

    def select(self, p, nominal):
        cost = np.sum(((p['controls'][0]-nominal)/SCALE)**2, axis=1)+.015*p['tv']+.025*p['route']
        if self.search_enabled:
            cost += self.cfg['stage3d_information_route_weight']*p['search_route']
        eligible = np.flatnonzero(p['invariant_valid'])
        if not len(eligible):
            eligible = np.flatnonzero(p['valid'])
        if len(eligible):
            return int(eligible[np.argmin(cost[eligible])]), 'invariant' if p['invariant_valid'][eligible[0]] else 'finite_only'
        if self.search_enabled:
            eligible = np.flatnonzero(p['static_valid'] & (p['immediate'] >= 0.))
            if len(eligible):
                # The complete horizon is still evaluated and remains invalid.
                # This exploratory fallback has only the original 0.8 s prefix
                # and static backup checks; it is explicitly uncertified.
                rank = .1*cost[eligible]+p['search_route'][eligible]
                return int(eligible[np.argmin(rank)]), 'uncertified_information_maneuver'
        return super().select(p, nominal)

    def solve(self, state, nominal, previous, belief, map_):
        started = perf_counter()
        u, status = super().solve(state, nominal, previous, belief, map_)
        path = np.array(self.detail['planned_states'])
        controls = np.array(self.detail['planned_controls'])
        adjusted = self.adjusted(path[:, None, :], belief.tick)[:, 0]
        terminal = float(self.terminal_margin(path[-1:, :2])[0][0])
        exact_rest = bool(np.all(path[self.stop_tick:, 3] == 0.) and controls[-1, 0] <= 0.)
        terminal_pass = bool(terminal >= 0. and exact_rest)
        persistent = bool(terminal_pass and adjusted.min() >= 0.)
        self.certificate['invariant'] = persistent
        self.detail.update(invariant_backup_valid=persistent, terminal_failure=not terminal_pass,
            dynamic_terminal_pass=terminal_pass, executed_persistent_certified=persistent,
            terminal_kind=('observed_absence_robust_rest' if not len(belief.active) else 'component_separated_rest') if terminal_pass else 'uncovered',
            absence_observed=not bool(len(belief.active)), absence_established_tick=self.absence_established_tick,
            active_support_count=len(belief.active), detection_ever=bool(belief.detected_ever),
            strict_terminal_rest=exact_rest, strict_prefix_margin=float(adjusted.min()),
            information_search_enabled=self.search_enabled, information_waypoint=self.lookout_point.tolist(),
            visibility_initialization_ms=self.visibility_initialization_ms,
            execution_mode='certified_backup' if persistent else 'finite_checked' if self.detail['finite_recovery_valid'] else 'uncertified_risk_reduction')
        if self.cfg.get("deadline_prefix_backup"):
            self.detail["checked_dynamic_prefix_samples"] = int(np.logical_and.accumulate(
                adjusted.min(axis=1) >= 0.).sum())
        self.detail['safety_compute_ms'] = status['safety_compute_ms'] = 1000*(perf_counter()-started)
        return u, status
