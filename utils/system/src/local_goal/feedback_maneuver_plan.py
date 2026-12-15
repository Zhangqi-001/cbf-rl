"""A temporary maneuver reference with freshly checked feedback each cycle."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .path_braking_recourse import PrefixPlan
from .rolling_static_recourse import propose


class FeedbackManeuverPlan(PrefixPlan):
    def __init__(self, env, intent, horizon):
        super().__init__(env.tick, intent.path, intent.controls,
            'observed_feedback_maneuver', intent.first)
        self.until_rejoin = getattr(env,'observed_feedback_until_rejoin',False)
        self.minimum_until = env.tick + horizon
        self.execution_horizon = min(30,env.cfg['max_steps']-env.tick) if self.until_rejoin else horizon
        self.stop_tick = env.tick + self.execution_horizon
        self.map, self.graph, self.navigator = env.map, env.graph, env.navigator
        self.parameters = env.mobile_parameters
        self.cfg = {k: v for k, v in env.cfg.items() if not any(word in k for word in
            ['seed', 'cases', 'clock_path', 'branch_data_maps', 'source_sha256'])}
        self.guide = env.online_guide
        original = np.asarray(env.online_reference)
        self.original_reference = original.copy()
        self.original_arc = np.r_[0.,np.linalg.norm(np.diff(original[:,:2],axis=0),axis=1).cumsum()]
        initial = int(np.linalg.norm(original[:,:2]-env.ego[:2],axis=1).argmin())
        self.minimum_join_arc = self.original_arc[initial]+.1
        endpoint = self.path[-1]
        angle = (original[:, 2] - endpoint[2] + np.pi) % (2 * np.pi) - np.pi
        nearest = int((np.linalg.norm(original[:, :2] - endpoint[:2], axis=1) +
            .25 * (1. - np.cos(angle))).argmin())
        self.reference = np.r_[self.path, original[min(nearest + 1, len(original)):]]
        self.reference_gap = float(np.linalg.norm(original[nearest, :2] - endpoint[:2]))

    @property
    def end_tick(self):
        return self.stop_tick

    def rejoin_status(self, state, tick):
        if not self.until_rejoin or tick < self.minimum_until:
            return None
        reference=self.original_reference
        angle=(reference[:,2]-state[2]+np.pi)%(2*np.pi)-np.pi
        distance=np.linalg.norm(reference[:,:2]-state[:2],axis=1)
        nearest=int((distance+.25*(1.-np.cos(angle))).argmin())
        joined=bool(distance[nearest]<=.45 and abs(angle[nearest])<=.4 and
            self.original_arc[nearest]>=self.minimum_join_arc)
        expired=tick>=self.stop_tick
        if not joined and not expired:
            return None
        return dict(reason='physical_reference_rejoined' if joined else 'maximum_feedback_duration',
            distance_m=float(distance[nearest]),heading_error_rad=float(abs(angle[nearest])),
            arc_progress_m=float(self.original_arc[nearest]-self.minimum_join_arc+.1),
            elapsed_intervals=tick-self.tick,reference_rejoined=joined,
            current_received_state_used=True,persistent_certified=False)

    def verify(self, safety, state, current, belief):
        began = perf_counter()
        detail = dict(plan_id=f'{self.source}:{self.tick}', source=self.source,
            created_tick=self.tick, end_tick=self.stop_tick,
            remaining_intervals=self.stop_tick - int(belief.tick), valid=False,
            finite_scope='recomputed_observed_feedback_window', persistent_certified=False,
            current_received_observation_used=True, old_open_loop_inputs_executed=False,
            original_planner_request_unchanged=True, reference_splice_gap_m=self.reference_gap)
        if not self.tick <= belief.tick < self.stop_tick:
            detail['reason'] = 'expired'
            return detail, None, None
        view = SimpleNamespace(cfg=self.cfg, parameters=self.parameters, map=self.map,
            graph=self.graph, navigator=self.navigator, safety=safety,
            ego=np.asarray(state).copy(), current=np.asarray(current).copy(),
            tick=int(belief.tick), belief=belief)
        plan, generation = propose(view, self.reference, moving_speed_required=False,
            task_guide=self.guide, motion_priority=True,
            reference_candidates=True, reference_ranking=True)
        detail['feedback_generation'] = generation
        if plan is None:
            detail.update(reason='no_checked_feedback_window',
                measured_feedback_ms=1000 * (perf_counter() - began))
            return detail, None, None
        checked, path, inputs = plan.verify(safety, state, current, belief)
        detail.update(checked, source=self.source, plan_id=f'{self.source}:{self.tick}',
            created_tick=self.tick, end_tick=self.stop_tick,
            remaining_intervals=self.stop_tick - int(belief.tick),
            finite_scope='recomputed_observed_feedback_window',
            measured_feedback_ms=1000 * (perf_counter() - began))
        return detail, path, inputs
