"""Learned optional intervention before the public braking reserve runs out."""
from time import perf_counter

import numpy as np

from .parallel_contract_adviser import Adviser, ParallelAdviserEnv
from .queue_viability_search import strict_brake_steps


def reserve_trigger(env, anticipation=None):
    if env.belief.detected_ever or env.online_reference is None:
        return None
    if env.contract_until is not None and env.tick < env.contract_until:
        return None
    previous = env.last_timing.get('online_recourse', {}).get('detail') or {}
    margin = previous.get('prefix_end_dynamic_margin')
    if margin is None:
        return None
    current = env.scheduled['control'] if env.scheduled is not None else env.current
    ticks = int(strict_brake_steps(np.asarray([env.ego[3]]), np.asarray([current[0]]), env.cfg)[0])
    target_speed = env.cfg['target_grid'] * np.sqrt(2) / (env.cfg['target_period_steps'] * env.cfg['dt'])
    reserve = target_speed * (ticks + 2) * env.cfg['dt'] + env.ego[3] * env.cfg['dt']
    if anticipation is None:
        anticipation = (0 if getattr(env, '_reserve_anticipation_consumed', False)
            else int(getattr(env, 'reserve_anticipation_ticks', 0)))
    anticipation = int(anticipation)
    query_distance = reserve + target_speed * anticipation * env.cfg['dt']
    if margin >= query_distance:
        return None
    return dict(previous_prefix_end_dynamic_margin=margin, reserve_distance=reserve,
        query_trigger_distance=query_distance, anticipation_intervals=anticipation,
        anticipation_only=bool(margin >= reserve),
        braking_ticks=ticks, public_target_speed=target_speed, source_tick=env.tick,
        hidden_truth_used=False, future_service_used=False)


# The watchdog temporarily wraps reserve_trigger. A deferred early query must
# check the physical boundary without consuming a separate watchdog attempt.
_physical_reserve_trigger = reserve_trigger


class ReserveAdviserEnv(ParallelAdviserEnv):
    def configure_reserve_model(self, model_root, matched_current=False, single_undetected_maneuver=False):
        self.primary_adviser = self.adviser
        self.reserve_adviser = Adviser(self, model_root)
        self.primary_match, self.reserve_match = self.adviser_matched_current, matched_current
        self.primary_finished = self.reserve_finished = False
        self._reserve_anticipation_consumed = False
        self.request_phase = self.previous_request_phase = None
        self.single_undetected_maneuver = single_undetected_maneuver

    def early_opportunity(self):
        return (self.request_phase is not None and
                not getattr(self, 'adviser_suppressed', False))

    def decide(self, observation):
        began = perf_counter()
        if getattr(self, '_anticipated_reserve_deferred', False):
            physical = _physical_reserve_trigger(self, anticipation=0)
            if physical is not None:
                self.reserve_finished = False
                self.adviser_attempts = 0
                self._anticipated_reserve_deferred = False
        holding = self.contract_until is not None and self.tick < self.contract_until
        primary = (not self.primary_finished and self.tick >= self.proactive_opportunity_tick
            and not self.belief.detected_ever and self.online_reference is not None and not holding)
        trigger = None if self.reserve_finished or not self.primary_finished else reserve_trigger(self)
        if (getattr(self, 'return_stall_recovery', False) and self.primary_finished and not holding
                and not self.belief.detected_ever and self.online_reference is not None
                and self.stalled_ticks >= 10 and self.ego[3] < .1
                and self.tick >= getattr(self, 'return_recovery_next', 0)
                and np.linalg.norm(self.goal - self.ego[:2]) > self.cfg['goal_radius']):
            trigger = dict(reason='observed_stall_without_detection', source_tick=self.tick,
                stalled_ticks=self.stalled_ticks, hidden_truth_used=False,
                future_service_used=False)
            if self.reserve_finished:
                self.reserve_finished = False
                self.adviser_attempts = 0
            self.adviser_horizon = 2
        phase = 'primary' if primary else 'reserve' if trigger is not None else None
        self.current_reserve_trigger = trigger
        self.adviser_post_dispatch = bool(phase == 'reserve' and
            getattr(self, 'reserve_admission_mode', 'feedback') == 'after_default')
        kind = getattr(self, 'adviser_candidate_kind', 'prefix')
        fast_version = (28. if getattr(self,'adviser_lean_return_transport',False) and
                getattr(self,'observed_legacy_priority',False) else
            27. if getattr(self,'adviser_lean_return_transport',False) else
            26. if getattr(self, 'adviser_rebuild_late_return', False) and
                getattr(self,'observed_legacy_priority',False) else
            25. if getattr(self,'observed_legacy_priority',False) else
            24. if getattr(self, 'adviser_rebuild_late_return', False) and
                getattr(self,'observed_guard_guided_choice',False) else
            23. if getattr(self,'observed_guard_guided_choice',False) else
            22. if getattr(self, 'adviser_rebuild_late_return', False) and
                getattr(self,'observed_repair_on_detection',False) else
            21. if getattr(self,'observed_repair_on_detection',False) else
            20. if getattr(self, 'adviser_rebuild_late_return', False) and
                getattr(self, 'observed_executable_handoff', False) else
            19. if getattr(self, 'observed_executable_handoff', False) else
            16. if getattr(self, 'adviser_rebuild_late_return', False) and
                getattr(self, 'observed_handoff_preference', False) else
            15. if getattr(self, 'observed_handoff_preference', False) else
            14. if getattr(self, 'adviser_rebuild_late_return', False) else
            13. if getattr(self, 'observed_reference_ranking', False) else
            12. if getattr(self, 'observed_reference_candidates', False) else
            11. if getattr(self, 'observed_motion_priority', False) else
            10. if getattr(self, 'observed_goal_guide', False) else
            9. if getattr(self, 'return_speed_cap', None) is not None else
            8. if getattr(self, 'observed_feedback_only', False) else
            7. if getattr(self, 'return_stall_recovery', False) or getattr(self, 'adviser_revalidate_unchanged', False) else 6.)
        if getattr(self, 'reserve_anticipation_ticks', 0) > 0:
            fast_version = 29.
        self.contract_version_override = (fast_version if kind == 'conditional_return_fast' else
            5. if kind == 'conditional_return' else 3.) if self.adviser_post_dispatch else 2.
        self.request_phase = phase
        if phase is not None:
            if phase != self.previous_request_phase:
                self.adviser_attempts = 0
            self.previous_request_phase = phase
            self.adviser = self.primary_adviser if phase == 'primary' else self.reserve_adviser
            self.adviser_matched_current = self.primary_match if phase == 'primary' else self.reserve_match
            self.adviser_allow_all_defaults = phase == 'reserve'
        sensor_ms = self.observe_ms
        self.observe_ms += 1000 * (perf_counter() - began)
        forced_reserve = getattr(self, 'reserve_forced_choice', None) if phase == 'reserve' else None
        previous_force = getattr(self, 'adviser_forced_choice', None)
        previous_selection_work = getattr(self, 'counterfactual_match_selection_work', False)
        if forced_reserve is not None:
            self.adviser_forced_choice = forced_reserve
            self.counterfactual_match_selection_work = True
        try:
            control, timing = super().decide(observation)
        finally:
            self.observe_ms = sensor_ms
            if forced_reserve is not None:
                self.adviser_forced_choice = previous_force
                self.counterfactual_match_selection_work = previous_selection_work
        return self.finish_reserve_advice(control, timing, phase, trigger, forced_reserve)

    def finish_reserve_advice(self, control, timing, phase, trigger, forced_reserve=None):
        """Complete the actual reserve policy after its dispatch decision."""
        event = timing.get('critical_contract')
        if event is not None and event.get('parallel_adviser'):
            admitted = event['execution_admission']['first_command_scheduled']
            finished = event['choice'] == 0 or admitted
            if finished and forced_reserve is not None:
                self.reserve_forced_choice = None
                event['single_reserve_counterfactual_forced'] = forced_reserve
            if finished and getattr(self,'adviser_force_once',False):
                self.adviser_forced_choice=None
            if phase == 'primary' and finished:
                self.primary_finished = True
                if admitted and self.single_undetected_maneuver:
                    self.reserve_finished = True
            elif phase == 'reserve' and finished:
                self.reserve_finished = True
                if trigger is not None and trigger.get('anticipation_only', False):
                    self._reserve_anticipation_consumed = True
                self._anticipated_reserve_deferred = bool(
                    event['choice'] == 0 and trigger is not None and
                    trigger.get('anticipation_only', False))
                self.return_recovery_next = self.tick + (30 if admitted else 10)
                event.update(decision_phase='reserve', contract_role='reserve_before_detection',
                             public_reserve_trigger=trigger)
        if phase is not None and self.adviser_attempts >= getattr(self, 'adviser_attempt_limit', 3):
            if phase == 'primary':
                self.primary_finished = True
            else:
                self.reserve_finished = True
                if trigger is not None and trigger.get('anticipation_only', False):
                    self._reserve_anticipation_consumed = True
                self._anticipated_reserve_deferred = bool(
                    trigger is not None and trigger.get('anticipation_only', False))
        timing['reserve_contract_guard'] = dict(phase=phase, trigger=trigger,
            primary_finished=self.primary_finished, reserve_finished=self.reserve_finished,
            primary_model_frozen_separately=True, no_future_truth=True)
        return control, timing

    def close(self):
        primary, reserve = getattr(self, 'primary_adviser', None), getattr(self, 'reserve_adviser', None)
        if reserve is not None:
            reserve.close()
            self.reserve_adviser = None
        if primary is not None:
            self.adviser = primary
            self.primary_adviser = None
        return super().close()


from .conditional_return import ConditionalReturnMixin


class ConditionalReserveEnv(ConditionalReturnMixin, ReserveAdviserEnv):
    pass
