"""Continuous post-detection recourse on the real committed-input boundary.

The original controller runs until its feedback library loses a full finite
backup. A continuous stopped plan can then be retained and reoptimized from
current observations. No source horizon is extended by retaining a remainder.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .mobile_admission import lawful_view
from .mobile_preserved import PreservedQueueEnv, PreservedWallEnv
from .plan_retention import FinitePlan
from .portable_flow import execution_modules, FinalFlowDeadlineMixin
from .queue_viability_search import DEFAULTS, assess, seed_knots
from .queue_viability_fast import rollout
from src.stage3e.execution import prediction


SETTINGS = dict(DEFAULTS, replan_intervals=5, retry_intervals=2)


def propose(view, original, settings, warm=None):
    began = perf_counter()
    c, s = view.cfg, view.safety
    s.prepare(view.belief, view.map)
    k, n, h = settings['knots'], settings['population'], s.steps+1
    targets = np.asarray([[[speed, curve]]*k for speed in [1.2, 2.]
        for curve in [-c['kmax'], -c['kmax']/2, 0., c['kmax']/2, c['kmax']]])
    x, u = rollout(view, targets)
    rx = np.concatenate([view.ego[None], original['path']])[:, None]
    ru = np.concatenate([view.current[None], original['controls']])[:, None]
    x, u = np.concatenate([rx, x], axis=1), np.concatenate([ru, u], axis=1)
    seed_labels = ['original_feedback']+['constant_turn']*len(targets)
    if warm is not None:
        controls = warm.copy()
        while len(controls) < h:
            rate = np.asarray([c['a_rate'], c['k_rate']])*c['dt']
            action = np.clip([c['amin'], 0.],
                np.maximum([c['amin'], -c['kmax']], controls[-1]-rate),
                np.minimum([c['amax'], c['kmax']], controls[-1]+rate))
            controls = np.concatenate([controls, action[None]])
        controls = controls[:h]
        path = prediction(view.ego, controls, c)
        x, u = np.concatenate([x, path[:, None]], axis=1), np.concatenate([u, controls[:, None]], axis=1)
        seed_labels.append('remaining_plan_with_new_full_window_check')
    initial = assess(view, x, u, settings)
    knots = seed_knots(view, x, u, k)
    mean = knots[int(np.argmin(initial['cost']))].copy()
    std = np.tile([settings['speed_std'], settings['curvature_std']], (k, 1))
    rng = np.random.default_rng(settings['proposal_seed']+int(view.tick))
    archive_x, archive_u, costs = [x], [u], [initial['cost']]
    histories = []
    for it in range(settings['iterations']):
        sampled = mean[None]+rng.normal(size=(n, k, 2))*std[None]
        sampled[:len(knots)] = knots
        sampled[len(knots)] = mean
        sampled[:, :, 0] = np.clip(sampled[:, :, 0], settings['speed_min'], settings['speed_max'])
        sampled[:, :, 1] = np.clip(sampled[:, :, 1], -c['kmax'], c['kmax'])
        xx, uu = rollout(view, sampled)
        a = assess(view, xx, uu, settings)
        elite = np.argsort(a['cost'], kind='stable')[:settings['elite']]
        mean, std = sampled[elite].mean(axis=0), np.maximum(sampled[elite].std(axis=0), [.08, .04])
        archive_x.append(xx)
        archive_u.append(uu)
        costs.append(a['cost'])
        histories.append(dict(iteration=it, finite=int(a['finite'].sum()),
            best_full=float(a['full'].max()), best_task=float(a['task'][elite[0]])))
    costs = np.concatenate(costs)
    index = int(np.argmin(costs))
    whole, inputs = np.concatenate(archive_x, axis=1), np.concatenate(archive_u, axis=1)
    controls = inputs[:, index].copy()
    path = prediction(view.ego, controls, c)
    exact = assess(view, path[:, None], controls[:, None], settings)
    plan = None if not exact['finite'][0] else FinitePlan(view.tick, path, controls,
        'continuous_queue_recourse', 'six_speed_curvature_knots', 'strict_exact_braking')
    d = dict(source_tick=view.tick, original_finite=original['finite'],
        original_full=original['full'], original_task=float(initial['task'][0]),
        selected_index=index, selected_seed=seed_labels[index] if index < len(seed_labels) else 'optimized',
        selected_full=float(exact['full'][0]), selected_task=float(exact['task'][0]),
        selected_route=float(exact['route'][0]), proposed=plan is not None,
        candidates=len(costs), iterations=histories, horizon_intervals=h,
        exact_reintegration_error=float(abs(whole[:, index]-path).max()),
        measured_search_ms=1000*(perf_counter()-began),
        full_source_occupancy=True, online_hidden_truth_used=False,
        future_observations_used=False, persistent_certified=False)
    assert d['exact_reintegration_error'] < 1e-8
    return plan, d


class QueueViabilityMixin:
    def configure_viability(self, settings=None):
        self.viability_settings = dict(SETTINGS, **(settings or {}))

    def reset(self, **kwargs):
        self.viability_plan = None
        self.viability_next_search = 0
        return super().reset(**kwargs)

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            originals = [(m, m.feedback, m.checked) for m in execution_modules()]
            self.viability_used = False
            self.viability_detail = dict(searched=False, used=False, dispatched=False,
                full_original_window=False, persistent_certified=False,
                online_hidden_truth_used=False, future_observations_used=False)

            def make_feedback(old):
                def feedback(safety, state, current, belief):
                    began = perf_counter()
                    result = old(safety, state, current, belief)
                    d = self.viability_detail
                    d.update(original_scope=result['scope'], original_finite=result['finite'])
                    if self.mobile_used:
                        self.viability_plan = None
                        d['release_reason'] = 'fully_checked_goal_path'
                        return result
                    if not belief.detected_ever:
                        return result
                    view = lawful_view(self, state, current, belief)
                    warm = None
                    check, path, inputs = dict(valid=False), None, None
                    if self.viability_plan is not None:
                        check, path, inputs = self.viability_plan.verify(safety, state, current, belief)
                        d['prior_recheck'] = check
                        if check['valid']:
                            warm = inputs
                        else:
                            self.viability_plan = None
                    active = self.viability_plan is not None
                    if (not result['finite'] or active) and belief.tick >= self.viability_next_search:
                        plan, proposal = propose(view, result, self.viability_settings, warm)
                        self.viability_next_search = belief.tick+(
                            self.viability_settings['replan_intervals'] if plan is not None else
                            self.viability_settings['retry_intervals'])
                        d.update(searched=True, proposal=proposal)
                        if plan is not None:
                            self.viability_plan = plan
                            d.update(selected_source_tick=plan.tick, selected_end_tick=plan.end_tick,
                                selected_path=plan.path.tolist(), selected_controls=plan.controls.tolist())
                    if self.viability_plan is not None:
                        check, path, inputs = self.viability_plan.verify(safety, state, current, belief)
                        d['recheck'] = check
                        if check['valid']:
                            self.viability_used = True
                            d.update(used=True, planned_next_input=inputs[1].tolist(),
                                source_tick=self.viability_plan.tick, absolute_end_tick=self.viability_plan.end_tick,
                                full_original_window=bool(len(inputs) >= safety.steps+1))
                            result = dict(control=inputs[1].copy(), path=path[1:].copy(),
                                controls=inputs[1:].copy(), scope='continuous_queue_recourse_remaining',
                                finite=True, immediate_valid=True, static=check['static'],
                                full=check['full'], immediate=check['immediate'])
                        else:
                            self.viability_plan = None
                    result['compute_ms'] = 1000*(perf_counter()-began)
                    return result
                return feedback

            def make_checked(old):
                def checked(safety, path, controls, belief):
                    value = old(safety, path, controls, belief)
                    if self.viability_used:
                        p = np.asarray(path)
                        goal = bool((np.linalg.norm(p[:, :2]-safety.goal, axis=1) < self.cfg['goal_radius']).any())
                        takeover = bool(value['finite'] and goal)
                        value.update(viability_original_finite=value['finite'],
                            viability_goal_takeover=takeover)
                        if not takeover:
                            value.update(finite=False, immediate_valid=False,
                                viability_preference_gate=True)
                    return value
                return checked

            for m, f, q in originals:
                m.feedback, m.checked = make_feedback(f), make_checked(q)
            try:
                yield
            finally:
                for m, f, q in originals:
                    m.feedback, m.checked = f, q

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        d = self.viability_detail
        d['dispatched'] = bool(self.viability_used and not timing['executor_deadline_miss']
            and not timing['planner_accepted'])
        if d['dispatched']:
            assert d['recheck']['valid'] and d['recheck']['strict_rest']
            assert np.max(abs(self.scheduled['control']-d['planned_next_input'])) < 1e-8
        if self.viability_plan is not None:
            index = self.tick-self.viability_plan.tick+1
            if index >= len(self.viability_plan.controls) or np.max(abs(
                    self.scheduled['control']-self.viability_plan.controls[index])) > 1e-8:
                self.viability_plan = None
                d['discarded_after_dispatch'] = True
        timing['queue_viability'] = d
        timing['measured_complete_chain_wall_ms'] = self.observe_ms+1000*(perf_counter()-began)
        return control, timing


class QueueViabilityEnv(QueueViabilityMixin, PreservedQueueEnv):
    pass


class QueueViabilityWallEnv(FinalFlowDeadlineMixin, QueueViabilityMixin, PreservedWallEnv):
    def decide(self, observation):
        control, timing = super().decide(observation)
        if timing['executor_deadline_miss']:
            self.viability_plan = None
            timing['queue_viability']['dispatched'] = False
            timing['queue_viability']['rejected_after_final_gate'] = True
        return control, timing
