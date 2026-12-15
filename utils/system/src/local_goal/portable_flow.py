"""Port the frozen flow-handoff logic to both existing execution backends.

The scoped hooks now reach the physical executor as well as the common-script
executor. Geometry, proposals, observations and plan verification stay shared.
There is one controller thread per process while these hooks are installed.
"""
from contextlib import contextmanager
from time import perf_counter, sleep

import numpy as np

from . import mobile_preserved as preserved
from .mobile_admission import lawful_view
from .mobile_preserved import PreservedQueueEnv, PreservedWallEnv
from .occupancy_flow_deadline import propose
from .task_goal_eligibility import TaskGoalEligibilityMixin
from src.stage2.safety import SCALE
from src.stage3d.safety import DynamicTerminalFilter


def execution_modules():
    import src.stage3e.env as physical
    import src.stage4a_verification.controlled_clock as clock
    return physical, clock


class PortableFlowMixin:
    def configure_commitment(self, mode):
        assert mode == 'commit_absolute'
        self.commit_mode = mode
        self.committed_flow = None
        self.commit_end = -1
        self.flow_admitted_once = False

    def propose_flow(self, view):
        return propose(view)

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            originals = [(m, m.feedback, m.checked) for m in execution_modules()]
            self.commit_used = False
            self.commit_detail = dict(mode=self.commit_mode, searched=False, used=False,
                admitted_once=self.flow_admitted_once, persistent_certified=False,
                source_expiry_extended=False)

            def make_feedback(original):
                def feedback(safety, state, current, belief):
                    started = perf_counter()
                    result = original(safety, state, current, belief)
                    d = self.commit_detail
                    d.update(reference_scope=result['scope'], reference_finite=result['finite'])
                    if self.mobile_used:
                        if self.committed_flow is not None:
                            d['release_reason'] = 'fully_checked_goal_path'
                        self.committed_flow = None
                        return result
                    if self.committed_flow is not None and belief.tick >= self.commit_end:
                        d.update(release_reason='declared_retention_end',
                            released_source_tick=self.committed_flow.tick,
                            released_absolute_end=self.committed_flow.end_tick)
                        self.committed_flow = None
                    view = lawful_view(self, state, current, belief)
                    critical = getattr(self, 'critical_default_only', False)
                    d['bulk_search_disabled_in_dispatch'] = critical
                    if (not critical and self.committed_flow is None and not self.flow_admitted_once
                            and not result['finite']):
                        plan, info, _ = self.propose_flow(view)
                        d.update(searched=True, proposal=info)
                        if plan is not None:
                            self.committed_flow = plan
                            self.flow_admitted_once = True
                            self.commit_end = plan.end_tick-1
                            d.update(admitted_once=True, admitted_source_tick=plan.tick,
                                admitted_path=plan.path.tolist(), admitted_inputs=plan.controls.tolist(),
                                original_absolute_end=plan.end_tick)
                    if self.committed_flow is not None:
                        check, path, inputs = self.committed_flow.verify(safety, state, current, belief)
                        d['recheck'] = check
                        if check['valid']:
                            self.commit_used = True
                            d.update(used=True, source_tick=self.committed_flow.tick,
                                absolute_end_tick=self.committed_flow.end_tick,
                                declared_retention_end=self.commit_end,
                                remaining_intervals=check['remaining_intervals'],
                                covers_original_window=check['remaining_intervals'] >= safety.steps+1,
                                planned_next_input=inputs[1].tolist())
                            result = dict(control=inputs[1].copy(), path=path[1:].copy(),
                                controls=inputs[1:].copy(), scope='flow_commitment_remaining_absolute_horizon',
                                finite=True, immediate_valid=True, static=check['static'],
                                full=check['full'], immediate=check['immediate'])
                        else:
                            d['release_reason'] = check['reason']
                            self.committed_flow = None
                    result['compute_ms'] = 1000*(perf_counter()-started)
                    return result
                return feedback

            def make_checked(original):
                def checked(safety, path, controls, belief):
                    value = original(safety, path, controls, belief)
                    if self.commit_used:
                        p, u = np.asarray(path), np.asarray(controls)
                        goal = bool((np.linalg.norm(p[:, :2]-safety.goal, axis=1)
                            < self.cfg['goal_radius']).any())
                        strict_rest = bool(p[-1, 3] == 0. and u[-1, 0] <= 0.)
                        goal_takeover = bool(value['finite'] and goal and strict_rest)
                        value.update(commitment_goal_takeover=goal_takeover,
                            original_planner_finite=value['finite'],
                            original_planner_immediate=value['immediate_valid'])
                        if not goal_takeover:
                            value.update(commitment_preference_gate=True, finite=False, immediate_valid=False)
                    return value
                return checked

            for m, feedback, checked in originals:
                m.feedback, m.checked = make_feedback(feedback), make_checked(checked)
            try:
                yield
            finally:
                for m, feedback, checked in originals:
                    m.feedback, m.checked = feedback, checked

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        d = self.commit_detail
        d['dispatched'] = bool(self.commit_used and not timing['executor_deadline_miss']
            and not timing['planner_accepted'])
        if d['dispatched']:
            assert d['recheck']['valid'] and d['recheck']['strict_rest']
            assert np.max(abs(self.scheduled['control']-d['planned_next_input'])) < 1e-8
        if self.committed_flow is not None:
            i = self.tick-self.committed_flow.tick+1
            if i >= len(self.committed_flow.controls) or np.max(abs(
                    self.scheduled['control']-self.committed_flow.controls[i])) > 1e-8:
                d.update(discarded_after_dispatch=True, release_reason='scheduled_input_diverged')
                self.committed_flow = None
        timing['flow_commitment'] = d
        timing['measured_commitment_wrapper_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = (
            timing['measured_observation_ms']+timing['measured_commitment_wrapper_ms'])
        return control, timing


class PortableInformationMixin:
    def configure_commitment(self, mode):
        assert mode == 'information_handoff'
        super().configure_commitment('commit_absolute')
        self.source_forecast_safety = None
        self.source_forecast_tick = None

    def propose_flow(self, view):
        plan, detail, pack = super().propose_flow(view)
        if plan is not None:
            assert self.source_forecast_safety is None
            safety = DynamicTerminalFilter(view.cfg, view.navigator, view.safety.goal,
                'dynamic_terminal_handover')
            safety.prepare(view.belief, view.map)
            self.source_forecast_safety, self.source_forecast_tick = safety, view.tick
        return plan, detail, pack

    def source_margin(self, path, tick):
        return float(self.source_forecast_safety.adjusted(np.asarray(path)[:, None], tick)[:, 0].min())

    @contextmanager
    def mobile_hooks(self):
        self.information_handoff_detail = dict(enabled=True, checks=[], feedback_release=False,
            planner_candidate_enabled=False, planner_release=False, online_hidden_truth_used=False,
            hypothetical_sensor_deletions_used=False, persistent_certified=False)
        with super().mobile_hooks():
            original_feedback = preserved.reference_feedback
            originals = [(m, m.checked) for m in execution_modules()]

            def feedback(safety, state, current, belief):
                result = original_feedback(safety, state, current, belief)
                if self.committed_flow is not None and result['finite']:
                    whole = np.concatenate([np.asarray(state)[None], result['path']])
                    margin = self.source_margin(whole, belief.tick)
                    enabled = bool(margin < -1e-6)
                    d = self.information_handoff_detail
                    d['checks'].append(dict(kind='original_feedback', tick=belief.tick,
                        source_tick=self.source_forecast_tick, current_full=result['full'],
                        no_new_observation_full=margin, release_enabled=enabled))
                    if enabled:
                        self.committed_flow = None
                        d.update(feedback_release=True, release_reason='observations_enable_full_feedback')
                return result

            def make_checked(original):
                def checked(safety, path, controls, belief):
                    value = original(safety, path, controls, belief)
                    if self.commit_used and value.get('commitment_preference_gate') and value.get('original_planner_finite'):
                        margin = self.source_margin(path, belief.tick)
                        enabled = bool(margin < -1e-6)
                        d = self.information_handoff_detail
                        d['checks'].append(dict(kind='original_planner', tick=belief.tick,
                            source_tick=self.source_forecast_tick, current_full=value['full'],
                            no_new_observation_full=margin, release_enabled=enabled))
                        if enabled:
                            value.update(finite=value['original_planner_finite'],
                                immediate_valid=value['original_planner_immediate'],
                                commitment_preference_gate=False, information_handoff_gate=True)
                            d['planner_candidate_enabled'] = True
                    return value
                return checked

            preserved.reference_feedback = feedback
            for module, checked in originals:
                module.checked = make_checked(checked)
            try:
                yield
            finally:
                preserved.reference_feedback = original_feedback
                for module, checked in originals:
                    module.checked = checked

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        d = self.information_handoff_detail
        d['planner_release'] = bool(d['planner_candidate_enabled'] and timing['planner_accepted'])
        if d['planner_release']:
            self.committed_flow = None
            d['release_reason'] = 'observations_enable_accepted_full_planner'
        d['source_tick'] = self.source_forecast_tick
        timing['information_handoff'] = d
        timing['measured_complete_chain_wall_ms'] = timing['measured_observation_ms']+1000*(perf_counter()-began)
        return control, timing


class FinalFlowDeadlineMixin:
    """Commit only after all new search, forecast and retention work completes."""
    def decide(self, observation):
        began = perf_counter()
        old_nominal, old_intent = self.nominal.copy(), self.safety.last_intent.copy()
        control, timing = super().decide(observation)
        pause = self.cfg.get('flow_final_gate_stress_pause_s', 0.)
        if pause and self.tick == self.cfg.get('flow_final_gate_stress_tick', 10):
            sleep(pause)
            timing['flow_final_gate_injected_pause_ms'] = 1000*pause
        cutoff = (self.tick+1)*self.cfg['dt']-self.cfg['sub_dt']
        gate_at = perf_counter()
        elapsed = gate_at-self.wall_started
        if elapsed > cutoff:
            self.scheduled.update(control=self.current.copy(), scope='flow_outer_deadline_hold',
                observation_tick=self.current_observation_tick, meta=self.current_meta)
            timing.update(planner_accepted=False, feedback_takeover=False,
                executor_deadline_miss=True, continuation_scope='flow_outer_deadline_hold',
                selected_finite=False, selected_immediate=False,
                selected_margins=dict(static=-100., full=-100., immediate=-100.),
                flow_outer_deadline_rejection=True)
            self.nominal, self.safety.last_intent = old_nominal, old_intent
            self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
            self.last_status = dict(backup_used=True, backup_failure=True)
        if timing['executor_deadline_miss']:
            self.mobile_plan = None
            if hasattr(self, 'committed_flow'):
                self.committed_flow = None
            for key in ['mobile_admission', 'flow_commitment']:
                if key in timing:
                    timing[key]['dispatched'] = False
            if 'task_goal_eligibility' in timing:
                timing['task_goal_eligibility']['mobile_dispatched'] = False
            if timing.get('information_handoff', {}).get('planner_release'):
                timing['information_handoff'].update(planner_release=False, rejected_after_outer_gate=True)
        service = self.observe_ms+1000*(perf_counter()-began)
        timing.update(actual_dispatch_abs_s=gate_at, actual_dispatch_s=elapsed,
            final_flow_cutoff_s=cutoff, final_deadline_includes_flow_wrappers=True,
            measured_complete_chain_wall_ms=service, wall_executor_service_ms=service,
            scheduled_action=self.scheduled['control'].tolist())
        return control, timing


class PortableInformationGoalQueueEnv(TaskGoalEligibilityMixin, PortableInformationMixin,
        PortableFlowMixin, PreservedQueueEnv):
    pass


class InformationGoalWallEnv(FinalFlowDeadlineMixin, TaskGoalEligibilityMixin,
        PortableInformationMixin, PortableFlowMixin, PreservedWallEnv):
    pass


class ReferenceWallEnv(FinalFlowDeadlineMixin, PreservedWallEnv):
    pass
