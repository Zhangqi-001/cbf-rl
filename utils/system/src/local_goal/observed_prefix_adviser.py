"""Optional detected-state prefix after the actual default is scheduled.

The first experiments force a named candidate only at this single queue.
Observed-only feedback resumes after the prefix, with no legacy critic handoff.
"""
from .conditional_return import ConditionalReturnMixin
from .parallel_contract_adviser import ParallelAdviserEnv


class ObservedPrefixAdviserEnv(ConditionalReturnMixin, ParallelAdviserEnv):
    def set_prefix(self, plan, intervals):
        super().set_prefix(plan, intervals)
        if getattr(self, 'observed_feedback_maneuver', False):
            from .feedback_maneuver_plan import FeedbackManeuverPlan
            if isinstance(plan, FeedbackManeuverPlan):
                # Its stored inputs describe the reference intent only. Fresh
                # feedback is rechecked at every observation and may outlive
                # that open-loop intent; RecourseEnv clamps ordinary prefixes.
                assert 0 < intervals <= plan.execution_horizon
                self.prefix_until = self.tick + intervals

    def early_opportunity(self):
        return (self.belief.detected_ever and self.online_reference is not None and
                not getattr(self,'observed_prefix_done',False) and
                self.tick>=getattr(self,'observed_adviser_next',0) and
                not getattr(self,'adviser_suppressed',False))

    def decide(self, observation):
        ending=None
        active_feedback=False
        existing=self.prefix_plan
        goal_program = getattr(self, 'observed_goal_program', False)
        active_goal = False
        if goal_program:
            from .observed_goal_program import ObservedGoalProgram
            active_goal = isinstance(existing, ObservedGoalProgram) and self.tick < self.prefix_until
        if getattr(self,'observed_feedback_until_rejoin',False):
            from .feedback_maneuver_plan import FeedbackManeuverPlan
            if isinstance(existing,FeedbackManeuverPlan):
                active_feedback=True
                ending=existing.rejoin_status(self.ego,self.tick)
                if ending is not None:
                    self.prefix_plan=None
                    self.prefix_until=self.contract_until=self.tick
        self.adviser_post_dispatch=True
        self.adviser_start_after_default=getattr(self,'observed_deferred_generation',False)
        self.contract_version_override=(46. if getattr(self,'observed_feedback_until_rejoin',False) else
            44.) if getattr(self,'observed_feedback_maneuver',False) else 40.
        if goal_program:
            self.contract_version_override = 49. if getattr(self, 'goal_program_renew_after_stop', False) else (
                48. if getattr(self, 'goal_program_stopping_backup', False) else 47.)
            if getattr(self, 'goal_program_speed_reserve', False):
                self.contract_version_override = 50.
            if getattr(self, 'critical_default_only', False):
                self.contract_version_override = 51.
            if getattr(self, 'goal_program_prefix_fallback', False):
                self.contract_version_override = 52.
            if getattr(self, 'goal_program_moving_renewal', False):
                self.contract_version_override = 53.
            if getattr(self, 'goal_program_match_default_horizon', False) or getattr(self, 'observed_terminal_risk_cost', 0.):
                self.contract_version_override = 55.
            if getattr(self, 'verified_goal_continuation', False):
                self.contract_version_override = 56.
        control,timing=super().decide(observation)
        if active_goal and self.prefix_plan is None:
            self.contract_until = self.prefix_until = self.tick + 1
            timing['goal_program_handoff'] = dict(reason='updated_observation_rejected_program',
                restore_original_next_cycle=True, persistent_certified=False)
            if getattr(self, 'goal_program_prefix_fallback', False):
                self.goal_program_force_prefix_fallback = True
                self.observed_prefix_done = False
                self.observed_adviser_next = self.tick + 1
                self.adviser_attempts = 0
                timing['goal_program_handoff']['force_prefix_fallback_next_cycle'] = True
            if getattr(self, 'goal_program_renew_after_stop', False):
                self.observed_prefix_done = False
                self.observed_adviser_next = self.tick + 1
                self.adviser_attempts = 0
        if active_feedback and ending is None and self.prefix_plan is None:
            self.contract_until=self.tick+1
            self.prefix_until=self.tick+1
            ending=dict(reason='feedback_window_unavailable',restore_original_next_cycle=True)
        if ending is not None:
            timing['feedback_maneuver_handoff']=ending
        event=timing.get('critical_contract')
        if event is not None and event.get('parallel_adviser'):
            admitted=event['execution_admission']['first_command_scheduled']
            if event['choice']==0 and goal_program:
                self.observed_adviser_next = self.tick + 5
            elif event['choice']==0 or admitted:
                self.observed_prefix_done=True
            event.update(decision_phase='detected',contract_role='complete_static_goal_program'
                if goal_program else 'observed_prefix_then_feedback',
                continuation_contract_version=self.contract_version_override,current_observation_used=True)
        return control,timing
