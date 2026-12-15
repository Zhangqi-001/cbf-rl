"""Use separate learned contracts before and after the first observation."""
from .conditional_return import ConditionalReturnPlan
from .parallel_contract_adviser import Adviser
from .post_default_adviser import decide_after_default
from .reserve_contract_adviser import ConditionalReserveEnv
from .observed_prefix_adviser import ObservedPrefixAdviserEnv


class JointObservedReserveEnv(ConditionalReserveEnv):
    def configure_observed_model(self,root,matched_current=False):
        names=['adviser_candidate_kind','adviser_choice_rule','adviser_maximum_candidates',
               'adviser_revalidate_unchanged','adviser_rebuild_late_return']
        saved={name:getattr(self,name,None) for name in names}
        try:
            goal_program = getattr(self, 'observed_goal_program', False)
            self.adviser_candidate_kind='observed_goal_program' if goal_program else 'observed_prefix_fast'
            hybrid = goal_program and getattr(self, 'goal_program_prefix_fallback', False)
            if hybrid:
                self.adviser_candidate_kind = 'observed_goal_or_prefix'
            self.adviser_choice_rule='task_first' if goal_program else 'learned_observed'
            self.adviser_maximum_candidates=6
            self.adviser_revalidate_unchanged=self.adviser_rebuild_late_return=False
            # The fallback changes candidate generation, not the policy head.
            # Keep the current continuation head active for both goal and
            # preserved-prefix candidates; otherwise the newly trained head is
            # silently bypassed whenever the hybrid path is enabled.
            self.observed_adviser=Adviser(self, root)
        finally:
            for name,value in saved.items():setattr(self,name,value)
        self.observed_matched_current=matched_current
        self.observed_attempts=0
        self.observed_prefix_done=False
        self.observed_default_horizon_limit=15
        self.return_continuation_commitment=None
        self._observed_detection_requery_armed=False

    def honoring_return_continuation(self):
        return (getattr(self,'honor_return_continuation',False) and
                getattr(self,'return_continuation_commitment',None) is not None)

    def can_improve_committed_continuation(self):
        return (self.honoring_return_continuation() and
                getattr(self,'improve_committed_continuation',False) and
                'improvement_admitted_tick' not in self.return_continuation_commitment)

    def early_opportunity(self):
        if self.honoring_return_continuation() and not (
                self.belief.detected_ever and self.can_improve_committed_continuation()):
            return False
        if self.belief.detected_ever:
            if (getattr(self, 'reserve_finished', False) and
                    not getattr(self, '_observed_detection_requery_armed', False)):
                # Once the reserve contract is complete, the first lawful
                # positive observation may arm a same-cycle observed query;
                # an unfinished reserve contract keeps its current handoff
                # intact until that contract reaches its boundary.
                self._observed_detection_requery_armed=True
                self.observed_prefix_done=False
                self.observed_adviser_next=self.tick
                self.observed_attempts=0
            if getattr(self, 'goal_program_force_prefix_fallback', False):
                return ObservedPrefixAdviserEnv.early_opportunity(self)
            if (getattr(self,'observed_renew_declines',False) and
                    getattr(self,'observed_last_actual_horizon',0)>self.observed_default_horizon_limit+5):
                return False
            return ObservedPrefixAdviserEnv.early_opportunity(self)
        return super().early_opportunity()

    def decide(self,observation):
        active_goal = False
        if (self.belief.detected_ever and
                getattr(self, 'reserve_finished', False) and
                not getattr(self, '_observed_detection_requery_armed', False)):
            self._observed_detection_requery_armed=True
            self.observed_prefix_done=False
            self.observed_adviser_next=self.tick
            self.observed_attempts=0
        if getattr(self, 'observed_goal_program', False):
            from .observed_goal_program import ObservedGoalProgram
            active_goal = isinstance(self.prefix_plan, ObservedGoalProgram) and self.tick < self.prefix_until
        if not self.belief.detected_ever or (self.honoring_return_continuation() and
                not self.can_improve_committed_continuation()):
            control,timing=super().decide(observation)
            return self.finish_return_advice(control, timing, active_goal)
        if isinstance(self.prefix_plan,ConditionalReturnPlan):
            self.prefix_plan=None
            self.prefix_until=self.contract_until=self.tick
        if getattr(self,'_return_controller_flags',None) is not None:
            self.rolling_detected,self.online_event_driven=self._return_controller_flags
            self._return_controller_flags=None
        self.adviser=self.observed_adviser
        self.adviser_matched_current=self.observed_matched_current
        self.adviser_attempts=self.observed_attempts
        goal_program = getattr(self, 'observed_goal_program', False)
        self.adviser_candidate_kind='observed_goal_program' if goal_program else 'observed_prefix_fast'
        if goal_program and getattr(self, 'goal_program_prefix_fallback', False):
            self.adviser_candidate_kind = 'observed_goal_or_prefix'
        self.adviser_horizon = int(getattr(self, 'observed_fallback_horizon', 10))
        self.adviser_post_dispatch=True
        self.adviser_start_after_default=getattr(self,'observed_deferred_generation',False)
        renew=getattr(self,'observed_renew_declines',False)
        committed=self.honoring_return_continuation()
        # After a real return, at most one replacement is allowed. Its outcome
        # is evaluated under the fixed continuation used to collect the label.
        self.observed_default_horizon_limit=26 if committed else 15
        version=(42. if getattr(self,'reliable_committed_value',False) else 40.) if committed else 41. if renew else 40.
        if goal_program:
            version = 50. if getattr(self, 'goal_program_speed_reserve', False) else 47.
            if getattr(self, 'critical_default_only', False):
                version = 51.
            if getattr(self, 'goal_program_prefix_fallback', False):
                version = 52.
            if getattr(self, 'goal_program_moving_renewal', False):
                version = 53.
            if getattr(self, 'goal_program_match_default_horizon', False) or getattr(self, 'observed_terminal_risk_cost', 0.):
                version = 55.
            if getattr(self, 'verified_goal_continuation', False):
                version = 56.
        self.contract_version_override=version
        control,timing=decide_after_default(self,observation)
        return self.finish_observed_advice(control, timing, active_goal, renew, committed, version)

    def finish_return_advice(self, control, timing, active_goal=False):
        """Establish a continuation contract only after real return admission."""
        event=timing.get('critical_contract')
        if (getattr(self,'honor_return_continuation',False) and event is not None and
                event.get('choice',0)>0 and
                event.get('execution_admission',{}).get('first_command_scheduled',False)):
            self.return_continuation_commitment=dict(
                accepted_tick=event['tick'],choice=event['choice'],
                contract_version=event.get('continuation_contract_version',
                    getattr(self, 'contract_version_override', 2.)),
                continuation='fixed_observed_feedback',
                learned_replacements_disabled=True,safety_feedback_retained=True)
        if self.honoring_return_continuation():
            timing['return_continuation_commitment']=dict(
                self.return_continuation_commitment,detected=self.belief.detected_ever)
        self.finish_goal_program_handoff(active_goal, timing)
        return control,timing

    def finish_observed_advice(self, control, timing, active_goal, renew, committed, version):
        """Finish the detected policy after the real post-default admission."""
        self.finish_goal_program_handoff(active_goal, timing)
        selected=timing.get('online_recourse',{}).get('rolling_detected',{}).get('selected') or {}
        if not (timing.get('selected_finite',False) or timing.get('selected_immediate',False)):
            self.observed_last_actual_horizon=0
        else:
            self.observed_last_actual_horizon=selected.get('horizon',0)
        self.observed_attempts=self.adviser_attempts
        event=timing.get('critical_contract')
        if event is not None and event.get('parallel_adviser'):
            admitted=event['execution_admission']['first_command_scheduled']
            if (getattr(self, 'goal_program_force_prefix_fallback', False) and
                    event.get('selection', {}).get('forced_after_goal_rejection', False) and
                    (event['choice'] == 0 or admitted)):
                self.goal_program_force_prefix_fallback = False
                event['goal_prefix_fallback_after_rejected_goal'] = True
            if event['choice']==0 and renew:
                self.observed_prefix_done=False
                reliable_pair=event.get('selection',{}).get('committed_reliable_pair_eligible',[])
                # A reliable alternative may become useful before the coarse
                # ten-cycle retry. Revisit that actual queue on the next cycle;
                # all computation and rechecks still use the original deadline.
                if committed and any(reliable_pair[1:]):
                    self.observed_focused_requery_until=self.tick+10
                focused=committed and self.tick<getattr(self,'observed_focused_requery_until',0)
                retry=1 if focused else 10
                self.observed_adviser_next=self.tick+retry
                event['next_advisory_after_intervals']=retry
                event['focused_requery_until_tick']=getattr(self,'observed_focused_requery_until',None)
                self.observed_attempts=0
            elif event['choice']==0 or admitted:
                self.observed_prefix_done=True
            if committed and admitted:
                self.return_continuation_commitment['improvement_admitted_tick']=self.tick
                self.return_continuation_commitment['improvement_choice']=event['choice']
            event.update(decision_phase='detected',contract_role='observed_prefix_then_feedback',
                current_observation_used=True,continuation_contract_version=version)
        elif renew and self.observed_attempts>=getattr(self,'adviser_attempt_limit',3):
            self.observed_attempts=0
            self.observed_adviser_next=self.tick+5
        timing['joint_observed_contract']=dict(detected=True,
            observed_prefix_done=self.observed_prefix_done,original_dispatch_budget_retained=True,
            renew_declines=renew,observed_attempts=self.observed_attempts,
            next_observed_advice_tick=getattr(self,'observed_adviser_next',self.tick))
        if committed:
            timing['return_continuation_commitment']=dict(self.return_continuation_commitment,
                detected=True,one_observed_improvement_available=self.can_improve_committed_continuation())
        return control,timing

    def finish_goal_program_handoff(self, active, timing):
        if active and self.prefix_plan is None:
            self.contract_until = self.prefix_until = self.tick + 1
            timing['goal_program_handoff'] = dict(reason='updated_observation_rejected_program',
                restore_original_next_cycle=True, persistent_certified=False)
            if getattr(self, 'goal_program_prefix_fallback', False):
                self.goal_program_force_prefix_fallback = True
                self.observed_prefix_done = False
                self.observed_adviser_next = self.tick + 1
                self.observed_attempts = 0
                self.adviser_attempts = 0
                timing['goal_program_handoff']['force_prefix_fallback_next_cycle'] = True

    def close(self):
        observed=getattr(self,'observed_adviser',None)
        if observed is not None:
            observed.close();self.observed_adviser=None
        return super().close()
