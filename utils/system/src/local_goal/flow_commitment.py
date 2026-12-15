"""Isolate execution commitment of one lawful occupancy-flow plan.

The same first admissible source plan is used in both variants. Retention is
either ten intervals or its original absolute endpoint, with current-support
rechecks. Goal-reaching full paths may take over. No hidden truth is read.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .mobile_preserved import PreservedQueueEnv
from .mobile_admission import lawful_view
from .occupancy_flow_deadline import propose


class FlowCommitmentEnv(PreservedQueueEnv):
    def configure_commitment(self, mode):
        assert mode in ('priority_ten', 'commit_absolute')
        self.commit_mode = mode
        self.committed_flow = None
        self.commit_end = -1
        self.flow_admitted_once = False

    @contextmanager
    def mobile_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        with super().mobile_hooks():
            old_feedback, old_checked = clock.feedback, clock.checked
            self.commit_used = False
            self.commit_detail = dict(mode=self.commit_mode, searched=False, used=False,
                admitted_once=self.flow_admitted_once, persistent_certified=False,
                source_expiry_extended=False)

            def feedback(safety, state, current, belief):
                started = perf_counter()
                result = old_feedback(safety, state, current, belief)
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
                if self.committed_flow is None and not self.flow_admitted_once and not result['finite']:
                    plan, info, _ = propose(view)
                    d.update(searched=True, proposal=info)
                    if plan is not None:
                        self.committed_flow = plan
                        self.flow_admitted_once = True
                        self.commit_end = (min(plan.end_tick-1, belief.tick+10)
                            if self.commit_mode=='priority_ten' else plan.end_tick-1)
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
                            covers_original_window=check['remaining_intervals']>=safety.steps+1,
                            planned_next_input=inputs[1].tolist())
                        result = dict(control=inputs[1].copy(), path=path[1:].copy(), controls=inputs[1:].copy(),
                            scope='flow_commitment_remaining_absolute_horizon', finite=True,
                            immediate_valid=True, static=check['static'], full=check['full'],
                            immediate=check['immediate'])
                    else:
                        d['release_reason'] = check['reason']
                        self.committed_flow = None
                result['compute_ms'] = 1000*(perf_counter()-started)
                return result

            def checked(safety, path, controls, belief):
                value = old_checked(safety, path, controls, belief)
                if self.commit_used:
                    p, u = np.asarray(path), np.asarray(controls)
                    goal = bool((np.linalg.norm(p[:,:2]-safety.goal, axis=1)<self.cfg['goal_radius']).any())
                    strict_rest = bool(p[-1,3]==0. and u[-1,0]<=0.)
                    goal_takeover = bool(value['finite'] and goal and strict_rest)
                    value.update(commitment_goal_takeover=goal_takeover,
                        original_planner_finite=value['finite'],
                        original_planner_immediate=value['immediate_valid'])
                    if not goal_takeover:
                        value.update(commitment_preference_gate=True, finite=False, immediate_valid=False)
                return value

            clock.feedback, clock.checked = feedback, checked
            try:
                yield
            finally:
                clock.feedback, clock.checked = old_feedback, old_checked

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        d = self.commit_detail
        d['dispatched'] = bool(self.commit_used and not timing['executor_deadline_miss']
            and not timing['planner_accepted'])
        if d['dispatched']:
            assert d['recheck']['valid'] and d['recheck']['strict_rest']
            assert np.max(abs(self.scheduled['control']-d['planned_next_input']))<1e-8
        if self.committed_flow is not None:
            i = self.tick-self.committed_flow.tick+1
            if i>=len(self.committed_flow.controls) or np.max(abs(
                    self.scheduled['control']-self.committed_flow.controls[i]))>1e-8:
                d['discarded_after_dispatch'] = True
                d['release_reason'] = 'scheduled_input_diverged'
                self.committed_flow = None
        timing['flow_commitment'] = d
        timing['measured_commitment_wrapper_ms'] = 1000*(perf_counter()-began)
        # Include this outer wrapper in the synchronous measured service value.
        timing['measured_complete_chain_wall_ms'] = (
            timing['measured_observation_ms']+timing['measured_commitment_wrapper_ms'])
        return control, timing
