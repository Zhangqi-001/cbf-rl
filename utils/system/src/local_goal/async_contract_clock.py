"""Actual-clock adapter for the existing finite-contract dispatch hook.

The compatibility, occupancy, rate and scope checks are copied from
FinalFallbackClock. Submission is external and nonblocking. A second deadline
check after the complete hook is mandatory in the caller.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

import src.stage4a_verification.controlled_clock as original_clock
from src.stage3e.execution import prediction,propagated
from src.stage2.safety import SCALE


def decide(self,obs):
    c = self.cfg;now = self.tick*c['dt'];deadline = now+c['dt']
    elapsed = lambda:1000*(perf_counter()-self.wall_started-now)
    timing = dict(observation_time_s=now,observation_ready_s=self.last_sense_done-self.wall_started,
        next_application_s=deadline,feedback_compute_ms=0.,planner_roundtrip_ms=0.,planner_compute_ms=0.,
        ipc_ms=0.,planner_launched=False,planner_accepted=False,stale_rejected=False,
        incompatible_rejected=False,feedback_takeover=False,switch_failure=False,result_age_ms=None)
    application_error = 0.
    if self.scheduled is not None:
        diff = self.ego-self.scheduled['predicted_state'];diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
        application_error = float(np.abs(diff).max())
        if application_error<=c['stage3e_state_tolerance']:
            self.current = self.scheduled['control'].copy()
            self.current_observation_tick = self.scheduled['observation_tick']
        else:timing['incompatible_rejected'] = True
    self.prev_u = self.current.copy()
    safety = self.safety;safety.prepare(self.belief,self.map)
    if safety.lookout is None:safety.initialize_lookout(self.belief,self.ego)
    selected = dict(control=self.current.copy(),scope='unverified_previous_input',finite=False,
        immediate_valid=False,static=-100.,full=-100.,immediate=-100.)
    selected_origin = self.current_observation_tick
    if self.variant_id=='delay_aware_feedback_backup':
        selected = original_clock.feedback(safety,self.ego,self.current,self.belief)
        timing['feedback_compute_ms'] = selected['compute_ms']
        timing['feedback_takeover'] = True;selected_origin = self.tick
    if self.pending is not None and self.pending['apply_tick']<=self.tick+1:
        result = self.pending
        timing['result_age_ms'] = 1000*(deadline-result['observation_tick']*c['dt'])
        if result['apply_tick']!=self.tick+1 or result['ready_s']>deadline-c['sub_dt']:
            timing['stale_rejected'] = True
        else:
            predicted = prediction(self.ego,[self.current],c)[-1]
            diff = predicted-result['predicted_state'];diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
            compatible = bool(np.abs(diff).max()<=c['stage3e_state_tolerance'] and
                np.abs(self.current-result['predicted_previous']).max()<1e-8)
            future = propagated(self.belief,self.tick+1)
            support_subset = not len(np.setdiff1d(future.active,result['predicted_active']))
            path = np.concatenate([self.ego[None],result['path']])
            began = perf_counter()
            recheck = original_clock.checked(safety,path,result['controls'],self.belief)
            recheck_ms = 1000*(perf_counter()-began)
            done = perf_counter()-self.wall_started
            rate_ok = bool(np.all(np.abs(result['control']-self.current)<=
                np.array([c['a_rate'],c['k_rate']])*c['dt']+1e-8))
            scope_ok = recheck['finite'] or (result['detail']['selection']=='uncertified_information_maneuver'
                and not self.belief.detected_ever and recheck['immediate_valid'])
            ready_check = done<=deadline-c['sub_dt']
            timing.update(predicted_switch_error=float(np.abs(diff).max()),support_subset=bool(support_subset),
                switch_recheck=recheck,measured_recheck_ms=recheck_ms,recheck_ms=recheck_ms,recheck_done_s=done)
            if compatible and support_subset and rate_ok and scope_ok and ready_check:
                selected = dict(control=result['control'],scope='planner_finite' if recheck['finite'] else 'planner_prefix_only',**recheck)
                timing['planner_accepted'] = True;timing['feedback_takeover'] = False
                self.nominal = result['nominal'].copy();selected_origin = result['observation_tick']
                p = result['path']
                safety.last_intent = np.array([p[12,3]/c['vmax'],((p[12,2]-p[0,2]+np.pi)%(2*np.pi)-np.pi)/np.pi])
            else:
                timing['incompatible_rejected'] = not (compatible and support_subset and rate_ok)
                timing['switch_failure'] = not scope_ok;timing['stale_rejected'] = not ready_check
        self.pending = None
    executor_ms = elapsed();ok = executor_ms<=(c['dt']-c['sub_dt'])*1000
    if not ok:
        selected = dict(control=self.current.copy(),scope='executor_deadline_miss_uncertified',finite=False,
            immediate_valid=False,static=-100.,full=-100.,immediate=-100.)
        timing.update(planner_accepted=False,feedback_takeover=False)
        selected_origin = self.current_observation_tick
    selected,selected_origin = self.before_final_schedule(selected,selected_origin,timing,ok)
    self.scheduled = dict(control=np.asarray(selected['control']).copy(),
        predicted_state=prediction(self.ego,[self.current],c)[-1],apply_tick=self.tick+1,
        observation_tick=selected_origin,scope=selected['scope'])
    timing.update(executor_ms=executor_ms,executor_deadline_miss=not ok,executor_done_s=now+executor_ms/1000,
        dispatch_time_s=deadline-c['sub_dt'],application_state_error=application_error,
        continuation_scope=selected['scope'],scheduled_action=self.scheduled['control'].tolist(),
        command_valid_from_s=deadline,command_valid_until_s=deadline+c['dt'],
        applicability_state_tolerance=c['stage3e_state_tolerance'],selected_finite=selected['finite'],
        selected_immediate=selected['immediate_valid'],selected_margins={k:selected[k] for k in ['static','full','immediate']},
        complete_chain_ms=executor_ms,observation_age_at_application_ms=1000*(now-self.current_observation_tick*c['dt']),
        next_command_observation_age_ms=1000*(deadline-selected_origin*c['dt']))
    self.last_timing = timing
    self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
    self.last_status = dict(backup_used=True,backup_failure=not selected['finite'])
    return self.current.copy(),timing


def queue_decide(self,obs):
    """Preserve metadata without reading or assigning a delay script."""
    from src.stage4b.env import QueueEnv
    reviewed = self.pending
    u,timing = super(QueueEnv,self).decide(obs)
    timing.update(mode='actual_wall_contract',measured_observation_ms=self.observe_ms)
    if reviewed is not None and reviewed['apply_tick']<=self.tick+1:
        origin = int(reviewed['observation_tick'])
        timing.update(reviewed_request_origin_tick=origin,
            accepted_request_origin_tick=origin if timing['planner_accepted'] else None,
            rejected_request_origin_tick=None if timing['planner_accepted'] else origin)
    timing['scheduled_meta'] = self.scheduled.get('meta')
    return u,timing


@contextmanager
def actual_clock():
    from .final_fallback_clock import FinalFallbackClock
    from src.stage4b.env import QueueEnv
    original,queue = FinalFallbackClock.decide,QueueEnv.decide
    FinalFallbackClock.decide,QueueEnv.decide = decide,queue_decide
    try:yield
    finally:FinalFallbackClock.decide,QueueEnv.decide = original,queue
