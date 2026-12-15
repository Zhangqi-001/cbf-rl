"""Optional advice after the original queue and planner request are prepared.

Default requests keep their measured start and completion times. A replacement
can change only the uncommitted next input, after a fresh physical check. The
already issued SAC packet remains authoritative and may be rejected later.
"""
from copy import deepcopy
import hashlib
import pickle
from time import perf_counter

import numpy as np

from .execution_default_contract import ExecutionDefaultProactiveEnv
from .path_braking_recourse import PrefixPlan
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction


LIFECYCLE = ('prefix_plan', 'prefix_start', 'prefix_until', 'rolling_detected',
             'online_next', 'contract_until')


def fingerprint(value):
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def selected_default(env, timing, reviewed, feedback):
    if timing['planner_accepted']:
        assert reviewed is not None
        path, controls = reviewed['path'], reviewed['controls']
        kind = 'already_accepted_planner'
    elif (feedback is not None and not timing['executor_deadline_miss'] and
          abs(np.asarray(feedback['control']) - env.scheduled['control']).max() < 1e-8):
        path, controls = feedback['path'], feedback['controls']
        kind = 'actually_selected_feedback'
    else:
        controls = np.asarray([env.current, env.scheduled['control']])
        path = prediction(env.ego, controls, env.cfg)
        return PrefixPlan(env.tick, path, controls, 'actual_queued_default', 'hold'), 'queued_hold'
    path = np.r_[env.ego[None], path]
    controls = np.r_[env.current[None], controls]
    assert len(path) == len(controls) + 1
    assert abs(controls[1] - env.scheduled['control']).max() < 1e-8
    # No interpolation or guessed future control enters the advisory reference.
    exact = prediction(env.ego, controls, env.cfg)
    assert abs(exact - path).max() < 1e-7
    return PrefixPlan(env.tick, path, controls, 'actual_queued_default', 'default'), kind


def decide_after_default(env, observation):
    eligible = (env.early_opportunity() and env.adviser_attempts < getattr(env, 'adviser_attempt_limit', 3)
        and not (env.contract_until is not None and env.tick < env.contract_until))
    original_current = env.current.copy()
    began, sensor_ms = perf_counter(), env.observe_ms
    env.adviser_active = False
    env.adviser_event = None
    env._post_adviser_feedback = None
    env._post_adviser_active = False
    version = float(getattr(env, 'contract_version_override', 3.))
    env.adviser_detail = dict(attempted=False, after_default_dispatch=True,
        actual_parallel_cpu_process=True, cutoff_ms=env.adviser_cutoff_ms,
        dispatch_budget_ms=(env.cfg['dt'] - env.cfg['sub_dt']) * 1000,
        continuation_contract_version=version, actual_wall_clock_servo=False,
        hidden_truth_used=False, issued_planner_packet_rewritten=False)
    active = False
    deferred_start=bool(getattr(env,'adviser_start_after_default',False))
    if eligible:
        if deferred_start:
            active=True
            # Retain the actual feedback geometry while preparing the default,
            # even though candidate work starts only after its horizon is known.
            env._post_adviser_active=True
            from .parallel_contract_adviser import dynamic_packet
            env._post_adviser_source_packet=deepcopy(dynamic_packet(env))
        else:
            message = env.adviser.start(env)
            if message is not None:
                env.adviser_attempts += 1
                active = True
                env._post_adviser_active = True
                env.adviser_detail.update(message, attempted=True, attempt=env.adviser_attempts)
    env.observe_ms += 1000 * (perf_counter() - began)
    reviewed = env.pending
    old_nominal, old_intent = env.nominal.copy(), env.safety.last_intent.copy()
    env.adviser_suppressed = True
    try:
        control, timing = ExecutionDefaultProactiveEnv.decide(env, observation)
    finally:
        env.observe_ms = sensor_ms
        env.adviser_suppressed = False
        env._post_adviser_active = False
    if not active:
        timing['parallel_adviser'] = env.adviser_detail
        return control, timing

    # This is the actual, already scheduled default, including planner priority
    # and the outer executor deadline check. Snapshot it before optional work.
    scheduled = deepcopy(env.scheduled)
    pending_hash = fingerprint(env.pending)
    busy_until = env.planner_busy_until
    default_executor_ms = timing['executor_ms']
    default_chain_ms = timing['complete_chain_ms']
    default_clock = {k:timing.get(k) for k in ('planner_start_s', 'planner_end_s',
        'planner_predicted_state', 'planner_predicted_previous', 'planner_return_control')}
    packet_matches_queue = None
    if timing['planner_launched']:
        expected = prediction(env.ego, [env.current, scheduled['control']], env.cfg)[-1]
        packet_matches_queue = bool(abs(expected - env.pending['predicted_state']).max() < 1e-7 and
            np.array_equal(env.pending['predicted_previous'], scheduled['control']))
        if not timing['executor_deadline_miss']:
            assert packet_matches_queue
    lifecycle = {name:getattr(env, name, None) for name in LIFECYCLE}
    clock_ms = lambda: sensor_ms + 1000 * (perf_counter() - began)
    result, event, admitted = None, None, False
    event_offset = 0.
    try:
        plan, kind = selected_default(env, timing, reviewed, env._post_adviser_feedback)
        horizon_limit=getattr(env,'observed_default_horizon_limit',None)
        candidate_kind = getattr(env, 'adviser_candidate_kind', None)
        prefix_fallback_eligible = True
        if horizon_limit is not None and candidate_kind in ('observed_prefix_fast', 'observed_goal_or_prefix'):
            rolling=timing.get('online_recourse',{}).get('rolling_detected',{}).get('selected') or {}
            prepared_horizon=rolling.get('horizon',len(plan.controls)-1)
            if not (timing.get('selected_finite',False) or timing.get('selected_immediate',False)):
                prepared_horizon=0
            env.adviser_detail.update(actual_default_moving_horizon=prepared_horizon,
                observed_default_horizon_limit=horizon_limit)
            prefix_fallback_eligible = prepared_horizon <= horizon_limit
            if prepared_horizon>horizon_limit and candidate_kind != 'observed_goal_or_prefix':
                env.adviser_detail.update(reason='healthy_actual_default_retained',
                    default_schedule_preserved=True,issued_planner_unchanged=True,
                    default_planner_launch_preserved=True)
                if not deferred_start:
                    env.adviser_attempts=max(0,env.adviser_attempts-1)
                env.observed_adviser_next=env.tick+1
                env._post_adviser_source_packet=None
                assert fingerprint(env.pending)==pending_hash and env.planner_busy_until==busy_until
                assert fingerprint(env.scheduled)==fingerprint(scheduled)
                timing['parallel_adviser']=env.adviser_detail
                return control,timing
        if deferred_start:
            message=env.adviser.start(env)
            if message is None:
                env.adviser_detail.update(reason='observed_worker_not_ready',default_schedule_preserved=True)
                timing['parallel_adviser']=env.adviser_detail
                return control,timing
            env.adviser_attempts+=1
            env.adviser_detail.update(message,attempted=True,attempt=env.adviser_attempts,
                candidate_generation_after_default=True)
        sent_wall_ms = clock_ms()
        # The base executor may have waited on a modeled planner completion.
        # Its in-process measurement can finish earlier in wall time; advice
        # cannot see the selected default before that causal service boundary.
        sent_ms = max(sent_wall_ms, default_chain_ms)
        cached_request=(env.adviser_detail.get('late_unchanged_queue_revalidation', False) or
                        env.adviser_detail.get('late_return_reconstruction', False))
        if cached_request:
            from .late_return_revalidation import renew
            cached = env.adviser.late_return_cache
            env.adviser.late_return_cache = None
            result = renew(env, cached)
            if result is None and getattr(env,'adviser_rebuild_late_return',False):
                from .late_return_reconstruction import rebuild
                rebuild_began=perf_counter()
                result=rebuild(env,cached)
                env.adviser_detail['late_reconstruction_ms']=1000*(perf_counter()-rebuild_began)
        else:
            payload = dict(plan=plan)
            if candidate_kind == 'observed_goal_or_prefix':
                payload['learned_prefix_fallback_eligible'] = prefix_fallback_eligible
            env.adviser.submit_default(payload, event_ms=sent_ms)
            parent_builder = getattr(env, 'build_progress_watchdog_result', None)
            if (parent_builder is not None and
                    getattr(env, '_progress_watchdog_parent_repair', False)):
                try:
                    result = parent_builder()
                    env.adviser_detail['parent_progress_task_repair'] = True
                except Exception as exc:
                    env.adviser_detail['parent_progress_task_repair_error'] = repr(exc)
                    result = None
            if result is None:
                result = env.adviser.receive((env.adviser_cutoff_ms - sent_ms) / 1000)
        arrival_wall = clock_ms()
        arrival = sent_ms + max(0., arrival_wall - sent_wall_ms)
        event_offset = max(0., arrival - arrival_wall)
        env.adviser_detail.update(default_kind=kind, default_scope=scheduled['scope'],
            default_executor_ms=default_executor_ms, default_complete_chain_ms=default_chain_ms,
            default_scheduled_action=scheduled['control'].tolist(), default_planner_clock=default_clock,
            issued_pending_sha256=pending_hash,
            issued_packet_matched_default_queue=packet_matches_queue,
            default_descriptor_sent_ms=sent_ms, result_arrival_ms=arrival,
            default_descriptor_sent_wall_ms=sent_wall_ms,
            result_received=result is not None)
        if (result is not None and arrival > env.adviser_cutoff_ms and
                env.adviser.revalidate_unchanged and result.get('plan') is not None):
            result['causal_ready_s'] = env.tick * env.cfg['dt'] + arrival / 1000
            env.adviser.late_return_cache = result
        if result is None or arrival > env.adviser_cutoff_ms:
            env.adviser_detail['reason'] = ('late_return_reconstruction_rejected'
                if cached_request and result is None else 'post_default_adviser_cutoff')
        else:
            error = env.ego - result['state']
            error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
            compatible = (result['source_tick'] == env.tick and abs(error).max() < 1e-8
                and abs(env.current - result['current']).max() < 1e-8
                and np.array_equal(env.belief.active, result['support']))
            env.adviser_detail.update(queue_compatible=compatible, bank_ms=result['bank_ms'],
                worker_ms=result['worker_ms'], proposed_choice=result['choice'])
            if not compatible:
                env.adviser_detail['reason'] = 'source_queue_changed'
            else:
                context = dict(scheduled=scheduled, pending_hash=pending_hash,
                    busy_until=busy_until, lifecycle=lifecycle, old_nominal=old_nominal,
                    old_intent=old_intent, default_executor_ms=default_executor_ms,
                    default_chain_ms=default_chain_ms, default_clock=default_clock,
                    version=version, original_current=original_current,
                    control=control, timing=timing, ready_ms=clock_ms() + event_offset)
                capture = getattr(env, 'post_default_capture_callback', None)
                if capture is not None:
                    capture_began = perf_counter()
                    capture(env, result, context)
                    # Diagnostic copying is outside the measured event service.
                    # Online execution never installs this callback.
                    began += perf_counter() - capture_began
                event, admitted = apply_ready_advice(env, result, context,
                    lambda: clock_ms() + event_offset)
                if (admitted and result.get('selection', {}).get(
                        'watchdog_task_repair_selected', False)):
                    from .progress_watchdog import mark_selected
                    # Count a repair only after the original queue, deadline,
                    # and current-belief recheck have all admitted it.
                    mark_selected(env)
    finally:
        env.adviser.cancel()
    return finish_ready_advice(env, context if result is not None and
        env.adviser_detail.get('queue_compatible', False) else dict(
            scheduled=scheduled, pending_hash=pending_hash, busy_until=busy_until,
            default_executor_ms=default_executor_ms, default_chain_ms=default_chain_ms,
            default_clock=default_clock, control=control, timing=timing),
        admitted, lambda: clock_ms() + event_offset)


def apply_ready_advice(env, result, context, clock_ms):
    """Apply a completed, same-queue result through the real admission path."""
    scheduled = context['scheduled']
    pending_hash = context['pending_hash']
    busy_until = context['busy_until']
    lifecycle = context['lifecycle']
    old_nominal = context['old_nominal']
    old_intent = context['old_intent']
    default_executor_ms = context['default_executor_ms']
    default_chain_ms = context['default_chain_ms']
    version = context['version']
    control, timing = context['control'], context['timing']
    admitted = False
    if 'training_input' in result:
        env.adviser_training_input = result['training_input']
        env.adviser_requested_controls = None if result['plan'] is None else result['plan'].controls.copy()
    if 'geometric_training_input' in result:
        if getattr(env,'adviser_geometry_inputs',None) is None:
            env.adviser_geometry_inputs=[]
        env.adviser_geometry_inputs.append(dict(result['geometric_training_input'],
            actual_result_source_tick=result['source_tick'],
            reauthored=bool(result['selection'].get('late_reference_reauthored',False))))
    choice = 0 if env.adviser_matched_current else result['choice']
    horizon = getattr(result.get('plan'), 'execution_horizon', getattr(env, 'adviser_horizon', 10))
    if (choice and getattr(env, 'preserve_observed_default_window', False) and
            env.belief.detected_ever and
            result.get('advice_kind', getattr(env, 'adviser_candidate_kind', None)) == 'observed_prefix_fast' and
            not result.get('selection', {}).get('watchdog_task_repair_selected', False) and
            not result.get('selection', {}).get('old_model_prediction_not_used', False)):
        default_window = int(env.adviser_detail.get('actual_default_moving_horizon', 0))
        advice_window = min(int(horizon), max(0, len(result['plan'].controls) - 1))
        if advice_window < default_window:
            # The existing worker distinguishes a risk-reducing recovery from
            # an ordinary learned improvement. A longer checked default window
            # alone cannot establish that its later task continuation is good.
            # This exception reuses that decision without changing its thresholds;
            # the independent queue/belief/deadline checks below still apply.
            risk_recovery = bool(
                getattr(env, 'risk_gated_window_recovery', False) and
                result.get('selection', {}).get('risk_gated_short_fallback', False) and
                result.get('selection', {}).get('risk_gated_candidate') == choice)
            if risk_recovery:
                result = dict(result, selection=dict(result['selection'],
                    short_window_risk_recovery=True,
                    recovery_prefix_horizon=advice_window,
                    actual_default_horizon=default_window,
                    model_risk_is_advisory=True))
                env.adviser_detail['shorter_observed_risk_recovery_reviewed'] = True
            else:
                selection = dict(result['selection'],
                    rejected_prefix_choice=choice,
                    rejected_prefix_horizon=advice_window,
                    actual_default_horizon=default_window,
                    preserved_default_observation_window=True,
                    selected=0)
                result = dict(result, choice=0, plan=None, option=-1, selection=selection)
                choice = 0
                env.adviser_detail['shorter_observed_prefix_rejected'] = True
    event = dict(tick=env.tick, choice=choice,
        mode='current' if not choice else 'maneuver_then_current',
        option=-1 if not choice else result['option'], bank=result['bank'],
        selection=result['selection'], decision_phase='early', parallel_adviser=True,
        after_default_dispatch=True, continuation_contract_version=version,
        hold_intervals=horizon if choice else 0, hidden_truth_used=False)
    event['default_execution_regime'] = 'critical_feedback_plus_adviser' if getattr(
        env, 'critical_default_only', False) else 'legacy_serial_backup_portfolio'
    if result.get('advice_kind', getattr(env, 'adviser_candidate_kind', None)) in (
            'observed_goal_program', 'observed_goal_program_stopping'):
        event.update(control_contract='observed_goal_program',
            complete_static_goal_program=True, current_observation_window_only=True,
            verified_stopping_backup_required=getattr(env, 'goal_program_stopping_backup', False),
            original_default_and_issued_request_retained=True)
    if not choice:
        env.adviser_detail['reason'] = 'current_controller_selected'
        env.early_contract_used = True
    else:
        if getattr(env,'observed_feedback_maneuver',False):
            from .feedback_maneuver_plan import FeedbackManeuverPlan
            assert env.belief.detected_ever
            result=dict(result,plan=FeedbackManeuverPlan(env,result['plan'],horizon))
            horizon=result['plan'].execution_horizon
            event.update(control_contract='observed_feedback_maneuver',
                hold_intervals=horizon,
                handoff_on_reference_rejoin=result['plan'].until_rejoin,
                open_loop_intent_is_reference_only=True,
                original_default_and_issued_request_retained=True)
        if (getattr(env, 'goal_program_match_default_horizon', False) and
                event.get('control_contract') == 'observed_goal_program'):
            moving = env.adviser_detail.get('actual_default_moving_horizon', 0)
            result['plan'].window = max(result['plan'].window, int(moving))
            result['plan'].__dict__.pop('_received_queue_cache', None)
            event.update(default_matched_dynamic_window=result['plan'].window,
                no_shorter_window_than_selected_default=True)
        env.safety.prepare(env.belief, env.map)
        check, path, inputs = result['plan'].verify(env.safety, env.ego, env.current, env.belief)
        env.adviser_detail['recheck'] = check
        budget_ms = (env.cfg['dt'] - env.cfg['sub_dt']) * 1000
        # Never repair a planner prediction to match the advice.
        assert fingerprint(env.pending) == pending_hash and env.planner_busy_until == busy_until
        if check['valid'] and not timing['executor_deadline_miss'] and clock_ms() <= budget_ms:
            env.set_prefix(result['plan'], horizon)
            env.contract_until = env.tick + horizon
            env.online_next = max(env.online_next, env.contract_until)
            env.rolling_detected = False
            env.scheduled.update(control=inputs[1].copy(), observation_tick=env.tick,
                scope='online_checked_moving_prefix',
                meta=dict(origin_tick=env.tick, source='feedback', recovery=None))
            decision_ms = clock_ms()
            admitted = decision_ms <= budget_ms
            if admitted:
                if (event.get('control_contract') == 'observed_goal_program' and
                        getattr(env, 'goal_program_feedback_continuation', False)):
                    # A goal witness is only checked on the currently received
                    # observation window. Keep the detected controller in a
                    # rolling feedback contract after admission instead of
                    # handing it back to the undetected/default route for the
                    # whole static horizon. The normal online recourse hook
                    # rechecks the prefix against the next public belief and
                    # may replace it only through the existing safety/deadline
                    # path.
                    env.rolling_detected = True
                    env.online_event_driven = True
                    env.online_next = env.tick
                    env.observed_detection_route_repaired = False
                    env.observed_detection_repair_next = env.tick
                    # Mark the rolling contract as an admitted detected
                    # prefix.  This keeps the progress watchdog eligible to
                    # open a task-repair query after the feedback route
                    # stalls; leaving it false would suppress that recovery
                    # path indefinitely.
                    env.observed_prefix_done = True
                    env._observed_progress_watchdog_start_tick = env.tick
                    event.update(control_contract='observed_goal_program_feedback',
                        feedback_continuation=True,
                        feedback_continuation_scope='rolling_detected_recourse',
                        static_goal_program_admission=True,
                        current_observation_window_only=True)
                if result['plan'].source == 'conditional_return':
                    env._return_controller_flags = (lifecycle['rolling_detected'], env.online_event_driven)
                env.nominal, env.safety.last_intent = old_nominal, old_intent
                env.safety.previous_intervention = float(np.linalg.norm((env.current - env.nominal) / SCALE))
                env.last_status = dict(backup_used=True, backup_failure=True)
                env.prefix_active = True
                env.prefix_detail = dict(requested=True, used=True, check=check,
                    start_tick=env.prefix_start, until_tick=env.prefix_until,
                    persistent_certified=False, online_hidden_truth_used=False)
                env.early_contract_used = True
                event['independent_recheck_passed'] = True
                timing.update(executor_ms=max(default_executor_ms, decision_ms),
                    executor_done_s=env.tick * env.cfg['dt'] + max(default_executor_ms, decision_ms) / 1000,
                    complete_chain_ms=max(default_chain_ms, decision_ms),
                    default_planner_accepted=timing['planner_accepted'], planner_accepted=False,
                    feedback_takeover=True, continuation_scope='online_checked_moving_prefix',
                    scheduled_action=env.scheduled['control'].tolist(), scheduled_meta=env.scheduled['meta'],
                    selected_finite=False, selected_immediate=True,
                    selected_margins={k:check[k] for k in ('static', 'full', 'immediate')},
                    continuous_prefix=env.prefix_detail,
                    next_command_observation_age_ms=env.cfg['dt'] * 1000)
                env.adviser_detail['reason'] = 'verified_override_after_default_schedule'
        if not admitted:
            env.scheduled = scheduled
            for name,value in lifecycle.items():
                setattr(env, name, value)
            env.adviser_detail['reason'] = 'post_default_recheck_or_deadline_rejected'
            if (event.get('control_contract') == 'observed_goal_program' and
                    getattr(env, 'goal_program_prefix_fallback', False)):
                env.goal_program_force_prefix_fallback = True
                env.observed_prefix_done = False
                env.observed_adviser_next = env.tick + 1
                env.observed_attempts = 0
                env.adviser_attempts = 0
                env.adviser_detail['goal_program_rejection_forces_prefix_fallback'] = True
    event['execution_admission'] = dict(first_command_scheduled=admitted,
        deadline_miss=bool(choice and not admitted and clock_ms() >
            (env.cfg['dt'] - env.cfg['sub_dt']) * 1000), no_verifier_bypass=True,
        original_planner_packet_retained=True)
    env.adviser_event = event
    env.contract_events.append(event)
    timing['critical_contract'] = event
    return event, admitted


def finish_ready_advice(env, context, admitted, clock_ms):
    """Check the unchanged issued packet and finish the dispatch receipt."""
    scheduled = context['scheduled']
    pending_hash = context['pending_hash']
    busy_until = context['busy_until']
    default_executor_ms = context['default_executor_ms']
    default_chain_ms = context['default_chain_ms']
    default_clock = context['default_clock']
    control = context['control']
    timing = context['timing']
    # The original planner's request, prediction and service schedule survive
    # BOTH a default choice and an accepted override without modification.
    assert fingerprint(env.pending) == pending_hash and env.planner_busy_until == busy_until
    assert all(timing.get(k) == value for k,value in default_clock.items())
    if not admitted:
        assert fingerprint(env.scheduled) == fingerprint(scheduled)
        assert timing['executor_ms'] == default_executor_ms
        assert timing['complete_chain_ms'] == default_chain_ms
    else:
        assert np.array_equal(env.scheduled['predicted_state'], scheduled['predicted_state'])
        assert env.scheduled['apply_tick'] == scheduled['apply_tick']
    env.adviser_detail.update(default_schedule_preserved=not admitted,
        issued_planner_unchanged=True, default_planner_launch_preserved=True,
        post_channel_done_ms=clock_ms())
    timing['complete_chain_with_adviser_ms'] = max(default_chain_ms, clock_ms())
    timing['parallel_adviser'] = env.adviser_detail
    return control, timing
