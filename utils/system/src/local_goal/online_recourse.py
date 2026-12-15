"""Generate recourse inside the original executor's measured deadline window."""
from contextlib import contextmanager
from time import perf_counter
import numpy as np

from .continuous_prefix_data import ContinuousPrefixEnv
from .moving_recourse import RecourseEnv, track
from .mobile_admission import lawful_view
from .portable_flow import execution_modules
from src.stage3e.execution import prediction


class OnlineRecourseEnv(RecourseEnv):
    def configure_online(self, reference, guide, mode='continuation_fast', native_rollout=False,
                         event_driven=False, budget_ms=None,s_contract=False,connected_s=False,budgeted_s=False,
                         prioritize_prefix=False,rolling_detected=False):
        self.online_reference = reference
        self.online_guide = guide
        self.online_mode = mode
        self.online_native_rollout = native_rollout
        self.online_event_driven = event_driven
        self.online_budget_ms = budget_ms
        self.online_detected = False
        self.online_next = 0
        self.relative_selector = None
        self.relative_pending = False
        self.relative_used = False
        self.s_contract_enabled=s_contract
        self.s_contract_used=False
        self.s_contract_connected=connected_s
        self.s_contract_budgeted=budgeted_s
        self.s_continuation_wait=None
        self.prioritize_prefix=prioritize_prefix
        self.rolling_detected=rolling_detected
        self.adviser_task_repair_enabled=False
        self._adviser_task_repair_result=None

    def configure_selector(self,selector):
        self.relative_selector=selector

    def _accept_adviser_task_repair(self, result):
        self._adviser_task_repair_result=result

    def _take_adviser_task_repair(self, state, current, reference_token):
        if not getattr(self,'adviser_task_repair_enabled',False):
            return None
        adviser=getattr(self,'adviser',None)
        if adviser is not None:
            adviser.poll_task_repair()
        # Queue snapshots may predate the asynchronous repair fields.  Treat
        # an absent result as the normal "no repair has arrived" state so a
        # compatibility replay can still run the frozen controller.
        result=getattr(self,'_adviser_task_repair_result',None)
        self._adviser_task_repair_result=None
        if result is None or result.get('error') is not None:
            return None
        target=np.asarray(result['target_state'])
        error=np.asarray(state)-target
        error[2]=(error[2]+np.pi)%(2*np.pi)-np.pi
        control_error=float(abs(np.asarray(current)-np.asarray(result['target_control'])).max())
        compatible=(int(result['target_tick'])==int(self.tick) and
            abs(error).max()<=self.cfg['stage3e_state_tolerance'] and
            control_error<1e-8 and result.get('reference_token')==reference_token)
        self.online_detail['adviser_task_repair_result']=dict(
            source_tick=result.get('source_tick'),target_tick=result.get('target_tick'),
            compatible=compatible,error=float(abs(error).max()),control_error=control_error,
            reference_match=result.get('reference_token')==reference_token,
            detail=result.get('detail'))
        if not compatible or result.get('reference') is None:
            return None
        return np.asarray(result['reference'])

    def _submit_adviser_task_repair(self):
        if (not getattr(self,'adviser_task_repair_enabled',False) or
                self.online_reference is None or getattr(self,'adviser_active',False) or
                getattr(self,'adviser_post_dispatch',False)):
            return
        adviser=getattr(self,'adviser',None)
        if adviser is None or self.scheduled is None:
            return
        target=prediction(self.ego,[self.current],self.cfg)[-1]
        packet=dict(source_tick=int(self.tick),target_tick=int(self.tick+1),
            state=target,target_state=target,target_control=np.asarray(self.scheduled['control']).copy(),
            control=np.asarray(self.scheduled['control']).copy(),goal=np.asarray(self.safety.goal).copy(),
            guide=self.online_guide,reference_token=id(self.online_reference),
            settings=dict(time_limit_s=.020 if self.online_budget_ms is not None else .035,
                maximum_nodes=1500))
        if adviser.submit_task_repair(packet):
            self.online_detail['adviser_task_repair_submitted']=dict(
                source_tick=self.tick,target_tick=self.tick+1)

    @contextmanager
    def mobile_hooks(self):
        # Keep the original fallback hooks. A valid selected prefix can be
        # rechecked before spending time computing a fallback it would replace.
        with super(ContinuousPrefixEnv, self).mobile_hooks():
            originals = [(m, m.feedback, m.checked) for m in execution_modules()]
            self.prefix_active = False
            self.prefix_detail = dict(requested=False, used=False,
                persistent_certified=False, online_hidden_truth_used=False)
            self.online_detail = dict(attempted=False, prefix_rechecked=False,
                proposed=False, compute_ms=0., source_tick=self.tick)

            def make_feedback(original):
                def feedback(safety, state, current, belief):
                    began = perf_counter()
                    retained_goal = False
                    if (getattr(self, 'verified_goal_continuation', False) and
                            getattr(self, 'rolling_detected', False) and
                            belief.detected_ever and self.prefix_plan is not None and
                            self.tick < self.prefix_until):
                        from .observed_goal_program import ObservedGoalProgram
                        if isinstance(self.prefix_plan, ObservedGoalProgram):
                            check, _, _ = self.prefix_plan.verify(
                                safety, state, current, belief)
                            retained_goal = bool(check['valid'])
                            self.online_detail['verified_goal_continuation'] = dict(
                                retained=retained_goal, source_tick=self.tick,
                                check=check, current_observation_only=True,
                                persistent_certified=False)
                            if retained_goal:
                                self.online_next = self.tick + 1
                    if (getattr(self,'rolling_detected',False) and
                            belief.detected_ever and not retained_goal):
                        from .rolling_detected_recourse import propose
                        view=lawful_view(self,state,current,belief)
                        observed_repair=(getattr(self,'observed_repair_on_detection',False) and
                            not getattr(self,'observed_detection_route_repaired',False) and
                            self.tick>=getattr(self,'observed_detection_repair_next',0))
                        displaced=(self.tick%5==0 and
                            np.linalg.norm(self.online_reference[:,:2]-state[:2],axis=1).min()>.6)
                        if (not getattr(self, 'asynchronous_reference_enabled', False) and
                                (observed_repair or displaced)):
                            from .nonholonomic_task_path import plan as repair
                            reference,_,detail=repair(view.map,state,view.safety.goal,view.cfg,
                                self.online_guide,settings=dict(time_limit_s=.020,maximum_nodes=1200),
                                initial_control=current)
                            self.online_detail['rolling_static_repair']=detail
                            if reference is not None:
                                self.online_reference=reference
                                if observed_repair:self.observed_detection_route_repaired=True
                            if observed_repair:
                                self.observed_detection_repair_next=self.tick+5
                                self.online_detail['received_detection_reference_repair']=dict(
                                    source_tick=self.tick,received_detection=True,
                                    actual_committed_input=current.tolist(),found=reference is not None,
                                    hidden_truth_used=False,dynamic_certificate=False)
                        rolling,detail=propose(view,self.online_reference)
                        self.online_detail['rolling_detected']=detail
                        if rolling is not None and rolling is not self.prefix_plan:
                            self.set_prefix(rolling,len(rolling.controls)-1)
                        self.online_next=self.tick+1
                    waiting=getattr(self,'s_continuation_wait',None)
                    if waiting is not None and self.tick>=waiting['tick']:
                        error=np.asarray(state)-waiting['state']
                        error[2]=(error[2]+np.pi)%(2*np.pi)-np.pi
                        if self.tick==waiting['tick'] and abs(error).max()<=self.cfg['stage3e_state_tolerance'] and abs(current-waiting['current']).max()<1e-8:
                            self.online_reference=waiting['reference']
                            self.online_detail['static_reference_reused']=True
                        self.s_continuation_wait=None
                    if getattr(self,'s_contract_enabled',False) and not self.s_contract_used and (
                            self.relative_pending or belief.detected_ever):
                        from .s_turn_contract import propose
                        budget=None
                        if self.s_contract_budgeted:
                            elapsed=1000*(perf_counter()-self._execution_outer_begin)
                            budget=max(0.,min(50.,(self.cfg['dt']-self.cfg['sub_dt'])*1000-
                                self._service_observation_ms-elapsed-8.))
                        maneuver,detail=propose(lawful_view(self,state,current,belief),
                            guide=self.online_guide,require_continuation=self.s_contract_connected,
                            continuation_budget_ms=budget)
                        self.online_detail['s_turn_contract']=detail
                        if maneuver is not None:
                            self.s_contract_used=True
                            self.set_prefix(maneuver,20)
                            self.online_next=max(self.online_next,self.tick+20)
                            if hasattr(maneuver,'continuation_reference'):
                                self.s_continuation_wait=dict(tick=self.tick+20,state=maneuver.path[20],
                                    current=maneuver.controls[20],reference=maneuver.continuation_reference)
                    if self.relative_selector is not None and not self.relative_used and (
                            self.relative_pending or belief.detected_ever):
                        from tools.probe_current_recourse_branches import candidate_bank
                        features,candidates,bank=candidate_bank(self,6)
                        if self.relative_selector.controller_descriptors:
                            from .current_recourse_features import controller_features
                            features=np.r_[features,controller_features(self)].astype(np.float32)
                        chosen,selection=self.relative_selector.choose(features,
                            [c['descriptor'] for c in candidates])
                        self.relative_used=True
                        common=selection.get('selected_common',False)
                        self.online_detail['relative_selection']=dict(selection,bank=bank,
                            source_tick=self.tick,selected_candidate=-2 if common else -1 if chosen==0 else
                                candidates[chosen-1]['index'])
                        if common:
                            self.prefix_plan=None
                            self.online_reference=None
                        elif chosen:
                            self.set_prefix(candidates[chosen-1]['plan'],10)
                            self.online_next=max(self.online_next,self.tick+10)
                    urgent = False
                    if self.online_event_driven:
                        urgent = bool(belief.detected_ever and not self.online_detected)
                        self.online_detected = bool(belief.detected_ever)
                        if self.prefix_plan is not None and self.tick < self.prefix_until:
                            previous, _, _ = self.prefix_plan.verify(safety, state, current, belief)
                            self.online_detail['previous_check'] = previous
                            urgent |= not previous['valid']
                        elif self.tick > 0:
                            urgent = True
                    self.online_detail['urgent'] = urgent
                    if (self.online_reference is not None and not retained_goal and
                            (self.tick >= self.online_next or urgent)):
                        self.online_next = self.tick + 5
                        view = lawful_view(self, state, current, belief)
                        adviser_reference=self._take_adviser_task_repair(
                            state,current,id(self.online_reference))
                        proposal, detail = track(view, self.online_reference,
                            self.online_mode, self.online_guide,
                            native_rollout=self.online_native_rollout, budget_ms=self.online_budget_ms,
                            repair_allowed=(adviser_reference is None and
                                not getattr(self,'_static_handoff_root_matched',False)),
                            repair_reference=adviser_reference)
                        self.online_detail.update(attempted=True,
                            proposed=proposal is not None, detail=detail,
                            proposal_ms=1000 * (perf_counter() - began))
                        if detail['finite_candidates']==0:
                            self.relative_pending=True
                        if proposal is not None:
                            self.set_prefix(proposal, 10)
                    if self.prefix_plan is not None and self.tick < self.prefix_until:
                        check, path, inputs = self.prefix_plan.verify(safety, state, current, belief)
                        self.online_detail['prefix_rechecked'] = True
                        self.prefix_detail.update(requested=True, check=check,
                            start_tick=self.prefix_start, until_tick=self.prefix_until)
                        if check['valid']:
                            self.prefix_active = True
                            self.mobile_used = self.commit_used = False
                            self.mobile_detail.update(used=False, replaced_by_prefix=True)
                            self.commit_detail.update(used=False, replaced_by_prefix=True)
                            self.mobile_plan = self.committed_flow = None
                            stopped = check.get('strict_rest', False)
                            elapsed = 1000 * (perf_counter() - began)
                            self.online_detail['compute_ms'] = elapsed
                            return dict(control=inputs[1].copy(), path=path[1:].copy(),
                                controls=inputs[1:].copy(), scope='online_stopped_prefix'
                                    if stopped else 'online_checked_moving_prefix',
                                finite=bool(stopped), immediate_valid=True,
                                static=check['static'], full=check['full'],
                                immediate=check['immediate'], compute_ms=elapsed)
                        self.prefix_plan = None
                    result = original(safety, state, current, belief)
                    result['compute_ms'] = 1000 * (perf_counter() - began)
                    self.online_detail['compute_ms'] = result['compute_ms']
                    return result
                return feedback

            def make_checked(original):
                def checked(safety, path, controls, belief):
                    result = original(safety, path, controls, belief)
                    if self.prefix_active:
                        result.update(prefix_preference_gate=True,
                            prefix_original_finite=result['finite'],
                            finite=False, immediate_valid=False)
                    return result
                return checked

            for module, feedback, checked in originals:
                module.feedback, module.checked = make_feedback(feedback), make_checked(checked)
            try:
                yield
            finally:
                for module, feedback, checked in originals:
                    module.feedback, module.checked = feedback, checked

    def decide(self, observation):
        control, timing = super().decide(observation)
        self._submit_adviser_task_repair()
        if getattr(self,'s_contract_connected',False) and timing['executor_deadline_miss'] and self.prefix_plan is not None and self.prefix_plan.source=='s_turn_contract' and self.prefix_plan.tick==self.tick:
            self.prefix_plan=None;self.s_contract_used=False;self.s_continuation_wait=None
            self.online_next=self.tick+1
            self.online_detail['s_contract_rejected_at_deadline']=True
        timing['online_recourse'] = self.online_detail
        return control, timing


@contextmanager
def measured_service():
    """Original measured event timing; this does not pace a real wall servo."""
    from src.stage4b.env import QueueEnv
    from src.stage3e.env import ExecutionEnv
    from src.stage4a_verification.controlled_clock import ControlledExecution
    old_clock, old_queue = ControlledExecution.decide, QueueEnv.decide

    def queue(self, observation):
        observation_ms=self.observe_ms
        self._service_observation_ms=observation_ms
        outer=getattr(self,'_execution_outer_begin',None)
        prework=0. if outer is None else 1000*(perf_counter()-outer)
        self.observe_ms=observation_ms+prework
        try:
            control, timing = super(QueueEnv, self).decide(observation)
        finally:
            self.observe_ms=observation_ms
        timing.update(mode='measured_event_service_with_prework',
            measured_observation_ms=observation_ms,pre_executor_wrapper_ms=prework,
            measured_event_service_includes_prework=True,
            observation_ready_s=self.tick*self.cfg['dt']+observation_ms/1000,
            scheduled_meta=self.scheduled.get('meta'))
        if timing['planner_launched']:
            result = self.planner.last_result
            timing.update(proposal_request=result['request'].tolist(),
                proposal_nominal=result['nominal'].tolist(), measured_policy_ms=result['policy_ms'])
        return control, timing

    ControlledExecution.decide, QueueEnv.decide = ExecutionEnv.decide, queue
    try:
        yield
    finally:
        ControlledExecution.decide, QueueEnv.decide = old_clock, old_queue
