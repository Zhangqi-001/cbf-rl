"""Lawful occupancy-weighted route proposals for the existing executor.

Only the waypoint table changes. The static route potential, all safety
constraints, and physical contact tests retain their original definitions.
This is a planning diagnostic, not a learned or certified safety mechanism.
"""
from time import perf_counter
import hashlib

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .env import LocalEnv
from .reserve_guard import parity
from src.stage3a.safety import CachedRoute
from src.stage3d.occupancy import CachedOccupancy


class ForecastRoute(CachedRoute):
    def __init__(self, base, belief, parameters):
        self.base = base
        self.cfg, self.graph, self.node_tree = base.cfg, base.graph, base.node_tree
        self.goal = base.goal.copy()
        # Keep the original reward, distance feature, and branch-progress term.
        self.cost = base.cost
        self.waypoints = base.waypoints.copy()
        self.parameters = parameters
        self.occupancy = CachedOccupancy(belief.graph, self.cfg)
        self.version = 0
        self.last_tick = None
        self.last_detected = False
        self.last_empty = False
        self.start, self.end = self.graph.edges.T
        self.lengths = np.linalg.norm(self.graph.ends-self.graph.starts, axis=1)
        self.planning_cost = base.cost.copy()
        self.next_edge = np.full(len(self.graph.nodes), -1, int)

    def due(self, belief):
        return (self.last_tick is None or
                belief.tick-self.last_tick >= self.parameters['replan_ticks'] or
                bool(belief.detected_ever) != self.last_detected or
                (not len(belief.active)) != self.last_empty)

    def update(self, belief, state):
        began = perf_counter()
        c, p, graph = self.cfg, self.parameters, self.graph
        self.occupancy.update(belief)
        distance = np.full(len(graph.nodes), np.inf)
        for offset in p['forecast_ticks']:
            tree = self.occupancy.tree(belief.tick+offset)
            if tree is not None:
                distance = np.minimum(distance, tree.query(graph.nodes)[0])
        radius = .5*np.hypot(c['vehicle_length'], c['vehicle_width'])
        target_speed = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        # Temporal padding is a soft route preference only. The unchanged
        # executor still checks all 100 ms points with its original bounds.
        temporal = max(np.diff(p['forecast_ticks']))*c['dt']/2*target_speed
        clearance = radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin']+temporal
        hazard = np.exp(-.5*(np.maximum(0., distance-clearance)/p['decay_m'])**2)
        if len(belief.active):
            weights = self.lengths*(1+p['risk_length_multiplier']*(hazard[self.start]+hazard[self.end])/2)
            nonzero = self.lengths > 0.
            matrix = csr_matrix((weights[nonzero], (self.start[nonzero], self.end[nonzero])),
                                shape=(len(graph.nodes), len(graph.nodes)))
            goal = int(np.argmin(np.linalg.norm(graph.nodes-self.goal, axis=1)))
            self.planning_cost = dijkstra(matrix, directed=False, indices=goal)
            legal = nonzero & (self.planning_cost[self.end] < self.planning_cost[self.start]-1e-8)
            ids = np.flatnonzero(legal)
            order = ids[np.lexsort((ids, weights[ids]+self.planning_cost[self.end[ids]], self.start[ids]))]
            self.next_edge[:] = -1
            if len(order):
                first = np.r_[True, np.diff(self.start[order]) != 0]
                self.next_edge[self.start[order[first]]] = order[first]
            self._waypoints()
        else:
            self.waypoints[:] = self.base.waypoints
            self.planning_cost = self.base.cost.copy()
            self.next_edge[:] = -1
        self.version += 1
        self.last_tick = int(belief.tick)
        self.last_detected = bool(belief.detected_ever)
        self.last_empty = not len(belief.active)
        here = int(self.nearest(state[:2])[0])
        return dict(tick=self.last_tick, version=self.version,
            route_compute_ms=1000*(perf_counter()-began),
            active_support_edges=len(belief.active), detected_ever=self.last_detected,
            support_sha256=hashlib.sha256(belief.active.tobytes()).hexdigest(),
            waypoint=self.waypoint(state[:2]).tolist(),
            base_waypoint=self.base.waypoint(state[:2]).tolist(),
            changed_waypoint_nodes=int(np.count_nonzero(np.linalg.norm(self.waypoints-self.base.waypoints, axis=1)>1e-8)),
            start_risk=float(hazard[here]), base_distance=float(self.distance(state[:2])[0]),
            planning_cost=float(self.planning_cost[here]),
            waypoint_sha256=hashlib.sha256(self.waypoints.tobytes()).hexdigest(),
            future_observations_assumed=False, online_hidden_truth_used=False)

    def _waypoints(self):
        graph = self.graph
        nodes = np.arange(len(graph.nodes))
        remain = np.full(len(nodes), 1.8)
        self.waypoints[:] = self.goal
        alive = np.isfinite(self.planning_cost)
        for _ in range(40):
            active = np.flatnonzero(alive & (self.planning_cost[nodes] >= .1) & (self.next_edge[nodes] >= 0))
            if not len(active):
                break
            live = np.zeros(len(nodes), bool)
            edge = self.next_edge[nodes[active]]
            length = self.lengths[edge]
            finish = length >= remain[active]
            chosen = active[finish]
            e = edge[finish]
            self.waypoints[chosen] = graph.starts[e]+(graph.ends[e]-graph.starts[e])*(remain[chosen]/length[finish])[:, None]
            continued = active[~finish]
            nodes[continued] = self.end[edge[~finish]]
            remain[continued] -= length[~finish]
            live[continued] = True
            alive = live


class RouteDiagnosticEnv(LocalEnv):
    mechanism = 'aligned_route'
    parameters = None
    parity_ticks = ()

    def reset(self, **kw):
        self._forecast_active = False
        self._route_update = None
        obs, info = super().reset(**kw)
        self.base_navigator = self.navigator
        if self.mechanism != 'original_feedback':
            self.forecast_route = ForecastRoute(self.base_navigator, self.belief, self.parameters)
            self._route_update = self.forecast_route.update(self.belief, self.ego)
            self.safety.navigator = self.forecast_route
            if self.mechanism.startswith('aligned_route'):
                self.navigator = self.forecast_route
                planner_env = self.planner.env
                planner_env.navigator = self.forecast_route
                planner_env.safety.navigator = self.forecast_route
                planner_env.metric_safety.navigator = self.forecast_route
                obs = self._route_observation(obs)
            self._forecast_active = True
            self.observe_ms += self._route_update['route_compute_ms']
        self.observe_cached = obs
        return obs, info

    def _route_observation(self, obs):
        obs = obs.copy()
        relative = self.navigator.waypoint(self.ego[:2])-self.ego[:2]
        theta = self.ego[2]
        body = np.array([np.cos(theta)*relative[0]+np.sin(theta)*relative[1],
                         -np.sin(theta)*relative[0]+np.cos(theta)*relative[1]])/3.
        obs[-13:-11] = np.clip(body, -1, 1)
        # Route distance remains the exact original static-map feature.
        assert np.array_equal(self.navigator.cost, self.base_navigator.cost)
        self.observe_cached = obs
        return obs

    def observe(self):
        obs = super().observe()
        if getattr(self, '_forecast_active', False):
            if self.forecast_route.due(self.belief):
                self._route_update = self.forecast_route.update(self.belief, self.ego)
                # A new waypoint table must invalidate action/path caches.
                for safety in [self.safety, self.planner.env.safety]:
                    safety.signature = None
                    safety.pack = None
            if self.mechanism.startswith('aligned_route'):
                obs = self._route_observation(obs)
        self.observe_cached = obs
        return obs

    def decide(self, observation):
        update = self._route_update
        self._route_update = None
        control, timing = super().decide(observation)
        if self.mechanism != 'original_feedback':
            timing['forecast_route'] = dict(version=self.forecast_route.version,
                update=update, mechanism=self.mechanism,
                controller_waypoint=self.safety.navigator.waypoint(self.ego[:2]).tolist(),
                policy_waypoint=self.navigator.waypoint(self.ego[:2]).tolist(),
                planner_waypoint=self.planner.env.safety.navigator.waypoint(self.ego[:2]).tolist(),
                route_in_policy_observation=self.mechanism.startswith('aligned_route'),
                original_static_potential_preserved=True)
            if self.mechanism.startswith('aligned_route'):
                assert self.navigator is self.safety.navigator is self.planner.env.safety.navigator
        if self.tick in self.parity_ticks:
            timing['backup_rollout_parity'] = parity(self.safety, self.ego, self.current, self.belief)
        return control, timing
