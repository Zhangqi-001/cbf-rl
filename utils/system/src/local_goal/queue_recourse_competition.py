"""Compare complete SAC and retained recourse paths at the current queue root.

Only an actually accepted planner result can replace the saved absolute plan.
Extending a remainder for ranking requires a fresh full-window safety check.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .mobile_admission import lawful_view
from .mobile_preserved import PreservedWallEnv
from .plan_retention import FinitePlan
from .portable_flow import execution_modules, FinalFlowDeadlineMixin
from .queue_viability_control import QueueViabilityEnv, QueueViabilityMixin
from .queue_viability_search import assess
from src.stage3e.execution import prediction


def full_window(view, controls, settings):
    """Reintegrate and assess a full horizon, including any newly added tail."""
    c = view.cfg
    inputs = np.asarray(controls).copy()
    h = view.safety.steps+1
    if len(inputs) > h:
        return None
    rate = np.asarray([c['a_rate'], c['k_rate']])*c['dt']
    while len(inputs) < h:
        lo = np.maximum([c['amin'], -c['kmax']], inputs[-1]-rate)
        hi = np.minimum([c['amax'], c['kmax']], inputs[-1]+rate)
        action = np.clip([c['amin'], 0.], lo, hi)
        inputs = np.concatenate([inputs, action[None]])
    path = prediction(view.ego, inputs, c)
    plan = FinitePlan(view.tick, path, inputs, 'full_window_comparison',
        'queue_rooted', 'freshly_checked_tail')
    check, path, inputs = plan.verify(view.safety, view.ego, view.current, view.belief)
    values = assess(view, path[:, None], inputs[:, None], settings) if check['valid'] else None
    return dict(plan=plan, check=check,
        task=None if values is None else float(values['task'][0]),
        route=None if values is None else float(values['route'][0]))


class QueueCompetitionMixin:
    @contextmanager
    def mobile_hooks(self):
        self.competition_candidate = None
        self.competition_detail = dict(checks=[], accepted_plan_saved=False,
            online_hidden_truth_used=False, future_observations_used=False,
            persistent_certified=False)
        with super().mobile_hooks():
            originals = [(m, m.checked) for m in execution_modules()]

            def make_checked(old):
                def checked(safety, path, controls, belief):
                    value = old(safety, path, controls, belief)
                    if not self.viability_used:
                        return value
                    original_finite = value.get('viability_original_finite', value['finite'])
                    if not original_finite:
                        return value
                    view = lawful_view(self, np.asarray(path)[0], self.current, belief)
                    inputs = np.concatenate([view.current[None], np.asarray(controls)])
                    candidate = full_window(view, inputs, self.viability_settings)
                    assert len(inputs) == safety.steps+1
                    current_check, _, remaining = self.viability_plan.verify(
                        safety, view.ego, view.current, belief)
                    incumbent = full_window(view, remaining, self.viability_settings) if current_check['valid'] else None
                    candidate_valid = candidate is not None and candidate['check']['valid']
                    incumbent_valid = incumbent is not None and incumbent['check']['valid']
                    choose = bool(candidate_valid and (value.get('viability_goal_takeover', False)
                        or not incumbent_valid or candidate['task'] < incumbent['task']-1e-9))
                    detail = dict(tick=int(belief.tick), planner_original_finite=True,
                        candidate_full_valid=bool(candidate_valid),
                        incumbent_new_full_valid=bool(incumbent_valid),
                        incumbent_remaining_intervals=0 if remaining is None else len(remaining),
                        compared_horizon_intervals=safety.steps+1,
                        candidate_task=candidate['task'] if candidate else None,
                        incumbent_task=incumbent['task'] if incumbent else None,
                        candidate_check=candidate['check'] if candidate else None,
                        incumbent_new_full_check=incumbent['check'] if incumbent else None,
                        preference_allows_planner=choose)
                    self.competition_detail['checks'].append(detail)
                    value.update(competition_checked=True, competition_allows_planner=choose)
                    if choose:
                        plan = candidate['plan']
                        plan.source, plan.first, plan.suffix = (
                            'accepted_sac_queue_recourse', 'original_sac', 'original_stopped_tail')
                        self.competition_candidate = plan
                        value.update(finite=True, immediate_valid=bool(value['static'] >= -1e-6
                            and value['immediate'] >= 0. and value['strict_rest']),
                            viability_preference_gate=False)
                    else:
                        value.update(finite=False, immediate_valid=False,
                            viability_preference_gate=True)
                    return value
                return checked

            for module, old in originals:
                module.checked = make_checked(old)
            try:
                yield
            finally:
                for module, old in originals:
                    module.checked = old

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        d = self.competition_detail
        plan = self.competition_candidate
        if plan is not None and timing['planner_accepted'] and not timing['executor_deadline_miss']:
            assert np.max(abs(self.scheduled['control']-plan.controls[1])) < 1e-8
            self.viability_plan = plan
            d.update(accepted_plan_saved=True, saved_plan_id=plan.identity,
                saved_source_tick=plan.tick, saved_end_tick=plan.end_tick,
                saved_path=plan.path.tolist(), saved_controls=plan.controls.tolist())
        d['candidate_not_saved'] = bool(plan is not None and not d['accepted_plan_saved'])
        timing['queue_competition'] = d
        timing['measured_complete_chain_wall_ms'] = self.observe_ms+1000*(perf_counter()-began)
        return control, timing


class QueueCompetitionEnv(QueueCompetitionMixin, QueueViabilityEnv):
    pass


class QueueCompetitionWallEnv(FinalFlowDeadlineMixin, QueueCompetitionMixin,
        QueueViabilityMixin, PreservedWallEnv):
    def decide(self, observation):
        control, timing = super().decide(observation)
        if timing['executor_deadline_miss']:
            self.viability_plan = None
            timing['queue_viability']['dispatched'] = False
            timing['queue_competition'].update(accepted_plan_saved=False,
                rejected_after_final_gate=True)
        return control, timing
