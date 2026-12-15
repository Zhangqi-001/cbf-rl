"""Commitment-aware route options on the unchanged delayed safety executor.

The frozen actor always sees its original static waypoint. Options alter a
request source and the feedback/planner navigator only after the two commands
in a dispatch packet have been committed. Neither truth nor a future clock is
read by this module. Option values are predictions, never safety certificates.
"""
import copy
from time import perf_counter

import numpy as np

from .common import features
from .env import LocalEnv
from .forecast_route import ForecastRoute
from src.stage3e.execution import prediction

NAMES = ['base_sac', 'base_tracker', 'forecast_tracker']
DESCRIPTOR_DIM = 14


class OptionEnv(LocalEnv):
    def reset(self, **kw):
        self.options_ready = False
        result = super().reset(**kw)
        self.base_navigator = self.navigator
        self.forecast_route = ForecastRoute(self.base_navigator, self.belief,
                                             self.callback.parameters['route_parameters'])
        self.route_update = self.forecast_route.update(self.belief, self.ego)
        self.observe_ms += self.route_update['route_compute_ms']
        self.option = 0
        self.options_ready = True
        return result

    def observe(self):
        obs = super().observe()
        if getattr(self, 'options_ready', False) and self.forecast_route.due(self.belief):
            self.route_update = self.forecast_route.update(self.belief, self.ego)
            if self.option == 2:
                self.invalidate()
        return obs

    def invalidate(self):
        for safety in [self.safety, self.planner.env.safety,
                       self.planner.env.metric_safety]:
            safety.signature = None
            safety.pack = None

    def select(self, option):
        nav = self.forecast_route if option == 2 else self.base_navigator
        if self.safety.navigator is not nav:
            self.invalidate()
        # The observed waypoint and task potential retain the original route.
        self.safety.navigator = nav
        self.planner.env.navigator = nav
        self.planner.env.safety.navigator = nav
        self.planner.env.metric_safety.navigator = nav
        self.option = int(option)
        assert self.navigator is self.base_navigator
        assert np.array_equal(nav.cost, self.base_navigator.cost)

    def decide(self, observation):
        old = self.option
        count = len(self.callback.decisions)
        u, timing = super().decide(observation)
        decision = self.callback.decisions[-1] if len(self.callback.decisions) > count else None
        if decision is not None:
            decision['candidate_window_pass'] = bool(
                self.planner.last_result['detail']['finite_recovery_valid'])
        timing['route_option'] = dict(feedback_option=old, next_feedback_option=self.option,
            dispatch=decision, route_update=self.route_update,
            original_actor_waypoint=True, committed_prefix_preserved=True)
        self.route_update = None
        return u, timing


class OptionController:
    def __init__(self, base, parameters, selector='base_sac', value=None):
        self.base, self.parameters = base, parameters
        self.selector, self.value = selector, value
        self.env = None
        self.until = -1
        self.current = 0
        self.force_option = None
        self.force_until = -1
        self.decisions = []
        self.record_features = False
        self.record_prefix = False
        self.last_x = None
        self.last_descriptors = None

    def candidates(self, packet):
        e, c = self.env, self.env.cfg
        state = prediction(packet['state'], packet['prefix'], c)[-1]
        previous = np.asarray(packet['prefix'])[-1]
        x = features(e, packet)
        requests = [np.asarray(self.base.predict(x[:72], deterministic=True)[0])]
        for nav in [e.base_navigator, e.forecast_route]:
            u = nav.actions(state[None, :], np.array([1.6]))[0]
            speed = np.clip(state[3]+u[0]/1.8, 0, c['vmax'])
            requests.append(np.array([2*speed/c['vmax']-1, u[1]/c['kmax']]))
        descriptors = []
        for option, request in enumerate(requests):
            nav = e.forecast_route if option == 2 else e.base_navigator
            # Route geometry is expressed at the present observed pose. The
            # explicit queue-conditioned nominal and slew slots below can be
            # removed without also deleting the route geometry.
            relative = nav.waypoint(packet['state'][:2])-packet['state'][:2]
            th = packet['state'][2]
            body = np.array([np.cos(th)*relative[0]+np.sin(th)*relative[1],
                             -np.sin(th)*relative[0]+np.cos(th)*relative[1]])/3.
            speed = (request[0]+1)*c['vmax']/2
            nominal = np.array([np.clip(1.8*(speed-state[3]), c['amin'], c['amax']),
                                request[1]*c['kmax']])
            at = nav.nearest(packet['state'][:2])[0]
            cost = nav.planning_cost[at] if option == 2 else nav.cost[at]
            d = np.r_[np.eye(3)[option], body, request, nominal/[3.5, 1.3],
                      (nominal-previous)/[c['a_rate']*c['dt'], c['k_rate']*c['dt']],
                      cost/70., e.base_navigator.distance(packet['state'][:2])[0]/35.,
                      float(option == self.current)]
            assert len(d) == DESCRIPTOR_DIM
            descriptors.append(np.clip(d, -1, 1))
        return x, np.asarray(descriptors, np.float32), np.asarray(requests, np.float32)

    def __call__(self, packet, planner):
        started = perf_counter()
        x, descriptors, requests = self.candidates(packet)
        self.last_x, self.last_descriptors = x.copy(), descriptors.copy()
        choice = self.current
        scores = None
        boundary = packet['tick'] >= self.until
        if self.force_option is not None and packet['tick'] < self.force_until:
            choice = self.force_option
            boundary = True
        elif boundary:
            if self.selector in NAMES:
                choice = NAMES.index(self.selector)
            elif self.selector == 'heuristic':
                # Same route library, no labels, network, rollout or truth.
                # Prefer aligned, low-slew requests; stay on the current option
                # for ties. Weighted route distance discourages long detours.
                scores = -np.linalg.norm(descriptors[:, 9:11], axis=1)-.2*descriptors[:, 11]
                scores += .05*descriptors[:, 13]
                choice = int(np.argmax(scores))
            else:
                scores = self.value.scores(x, descriptors)
                choice = int(np.argmax(scores))
            self.until = packet['tick']+self.parameters['hold_ticks']
        self.current = int(choice)
        self.env.select(choice)
        detail = dict(tick=int(packet['tick']), apply_tick=int(packet['apply_tick']),
            option=int(choice), option_name=NAMES[choice], selection_boundary=bool(boundary),
            hold_until=int(self.until), scores=None if scores is None else scores.tolist(),
            prefix=np.asarray(packet['prefix']).tolist(), request=requests[choice].tolist(),
            candidate_requests=requests.tolist(), selection_ms=1000*(perf_counter()-started))
        if self.record_features:
            detail.update(x=x.tolist(), descriptors=descriptors.tolist())
        if self.record_prefix:
            # Offline diagnostic of the already committed prefix. No terminal
            # rest condition is imposed on these two in-flight commands.
            path = prediction(packet['state'], packet['prefix'], self.env.cfg)
            s = planner.env.metric_safety
            s.prepare(self.env.belief, self.env.map)
            margins = s.adjusted(path[:, None, :], packet['tick'])[:, 0]
            detail['committed_prefix_constraints_pass'] = bool(margins.min() >= -1e-6)
            detail['committed_prefix_margin'] = float(margins.min())
        self.decisions.append(detail)
        return requests[choice]


def clone(env):
    control = env.callback
    shared = [control.base, control.parameters, env.cfg, env.map, env.graph,
              env.base_navigator, env.delay_script]
    if control.value is not None:
        shared.append(control.value)
    result = copy.deepcopy(env, {id(v): v for v in shared})
    result.callback.env = result
    assert result.planner.owner is result and result.planner.callback is result.callback
    assert result.forecast_route is not env.forecast_route
    assert result.safety.navigator in (result.base_navigator, result.forecast_route)
    return result
