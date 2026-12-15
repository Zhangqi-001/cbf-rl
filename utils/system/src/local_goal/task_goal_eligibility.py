"""Admit the original full reach-goal paths before global support collapse.

Only the proposal trigger changes. Original fourteen laws, complete source
occupancy, strict rest, path retention and every dispatch check are reused.
An existing unknown target host elsewhere is not itself a reason to skip a
goal path that passes the unchanged full finite-path verifier.
"""
from time import perf_counter

import numpy as np

from .mobile_admission import lawful_view, propose
from .mobile_preserved import PreservedQueueEnv
from .flow_information_handoff import InformationHandoffEnv


class TaskGoalEligibilityMixin:
    def reset(self, **kwargs):
        self.task_goal_next_search = 0
        return super().reset(**kwargs)

    def decide(self, observation):
        began = perf_counter()
        b, c = self.belief, self.cfg
        detail = dict(searched=False, admitted=False, persistent_certified=False,
            original_gate=bool(b.detected_ever or not len(b.active)),
            online_hidden_truth_used=False, future_observations_used=False)
        critical = getattr(self, 'critical_default_only', False)
        if critical:
            detail['bulk_search_disabled_in_dispatch'] = True
        if (not critical and not detail['original_gate'] and self.mobile_plan is None
                and self.tick >= self.task_goal_next_search):
            horizon = min(self.mobile_settings['max_mobile_intervals'], c['max_steps']-self.tick)
            distance = float(np.linalg.norm(self.ego[:2]-self.goal))
            reachable_bound = c['vmax']*horizon*c['dt']+c['goal_radius']
            detail.update(goal_distance=distance, optimistic_distance_bound=reachable_bound)
            if distance <= reachable_bound:
                self.task_goal_next_search = self.tick+self.mobile_settings['retry_intervals']
                current = self.current.copy()
                if self.scheduled is not None:
                    error = self.ego-self.scheduled['predicted_state']
                    error[2] = (error[2]+np.pi) % (2*np.pi)-np.pi
                    if np.max(abs(error)) <= c['stage3e_state_tolerance']:
                        current = self.scheduled['control'].copy()
                self.safety.prepare(b, self.map)
                view = lawful_view(self, self.ego, current, b)
                plan, proposal = propose(view, self.mobile_settings, stopped_tail=True)
                detail.update(searched=True, proposal=proposal, admitted=plan is not None)
                if plan is not None:
                    detail.update(source_tick=plan.tick, path=plan.path.tolist(),
                        controls=plan.controls.tolist(), original_end_tick=plan.end_tick,
                        goal_tick=plan.tick+plan.goal_offset, family=plan.family)
                    self.mobile_plan = plan
        detail['measured_extra_search_ms'] = 1000*(perf_counter()-began)
        control, timing = super().decide(observation)
        detail['mobile_dispatched'] = timing['mobile_admission']['dispatched']
        if detail['admitted'] and detail['mobile_dispatched']:
            assert timing['mobile_admission']['recheck']['valid']
            assert timing['mobile_admission']['recheck']['strict_rest']
        timing['task_goal_eligibility'] = detail
        timing['measured_complete_chain_wall_ms'] = (
            timing['measured_observation_ms']+1000*(perf_counter()-began))
        return control, timing


class GoalEligibilityEnv(TaskGoalEligibilityMixin, PreservedQueueEnv):
    pass


class InformationGoalEligibilityEnv(TaskGoalEligibilityMixin, InformationHandoffEnv):
    pass
