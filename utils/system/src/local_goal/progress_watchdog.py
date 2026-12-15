"""One-shot task-progress watchdogs for already-admitted contracts.

The watchdog is deliberately outcome-free at decision time.  It only uses the
public goal distance and the environment's causal progress counter to decide
whether another bounded adviser query is worth attempting.  The resulting
candidate still goes through the normal same-queue, rate, deadline and safety
rechecks before it can be applied.
"""

from math import hypot


def viability_trigger(env):
    """Request recourse before a public moving tube loses braking reserve.

    This is a scheduling signal, not a terminal-set certificate. It reads the
    previous received observation's checked horizons and the currently queued
    input. Every proposed replacement must still pass current admission.
    """
    if (not getattr(env, 'contract_viability_watchdog', False) or
            not getattr(env, 'progress_watchdog', False) or
            not env.belief.detected_ever or
            getattr(env, '_progress_watchdog_pending_trigger', None) is not None):
        return None
    if getattr(env, '_progress_watchdog_state', None) is None:
        reset(env)
    tick = int(env.tick)
    attempts = int(getattr(env, '_viability_watchdog_attempts', 0))
    last_tick = int(getattr(env, '_viability_watchdog_last_tick', -1000))
    record = getattr(env, '_progress_watchdog_state', {})
    if (attempts >= 4 or tick - last_tick < 5 or
            int(record.get('uses', 0)) >= int(record.get('max_uses', 4))):
        return None
    previous = (getattr(env, 'last_record', None) or {}).get('timing', {})
    rolling = (previous.get('online_recourse') or {}).get('rolling_detected') or {}
    counts = rolling.get('valid_by_horizon')
    if not counts:
        # A short admitted prefix can be renewed by the normal controller.
        # Only an explicitly searched frontier that has become short is an
        # alarm; prefix duration alone produced destructive false positives.
        return None
    selected = rolling.get('selected') or {}
    tail_margin = selected.get('stopped_tail_dynamic_margin')
    # A dynamically checked stopped remainder already supplies a reserve;
    # the watchdog targets short tubes whose remainder is unverified/unsafe.
    if tail_margin is not None and float(tail_margin) >= 0.:
        return None
    horizon_source = 'rolling_candidate_bank'
    available = max((int(h) for h, n in counts.items() if int(n) > 0), default=0)
    source_tick = int(round(float(getattr(env, 'last_record')['t']) / env.cfg['dt']))
    age = tick - source_tick
    if age < 0 or age > 2:
        return None
    remaining = max(0, available - age)
    import numpy as np
    from .queue_viability_search import strict_brake_steps
    scheduled = getattr(env, 'scheduled', None)
    current = np.asarray(scheduled['control'] if scheduled is not None else env.current)
    speed = float(np.clip(env.ego[3] + current[0] * env.cfg['dt'], 0., env.cfg['vmax']))
    braking = 1 + int(strict_brake_steps(
        np.asarray([speed]), np.asarray([float(current[0])]), env.cfg)[0])
    if remaining >= braking + 1:
        return None
    env._viability_watchdog_attempts = attempts + 1
    env._viability_watchdog_last_tick = tick
    return dict(reason='contract_horizon_below_braking_reserve',
        source_tick=tick, checked_observation_tick=source_tick,
        detected=True, available_horizon=available,
        horizon_source=horizon_source,
        remaining_horizon=remaining, braking_intervals=braking,
        stopped_tail_dynamic_margin=tail_margin, attempt=attempts + 1,
        hidden_truth_used=False, future_service_used=False)


def reset(env):
    """Reset episode-local progress state without reading hidden truth."""
    env._viability_watchdog_attempts = 0
    env._viability_watchdog_last_tick = -1000
    distance = float(hypot(*(env.goal[:2] - env.ego[:2])))
    env._progress_watchdog_state = dict(
        best_distance=distance,
        best_tick=int(getattr(env, 'tick', 0)),
        used=False,
        attempts=0,
        max_attempts=1,
        uses=0,
        max_uses=1,
        next_tick=0,
        last_trigger=None,
    )


def enable_chain(env, *, max_uses=4, max_attempts=8):
    """Enable bounded retries for selected task-repair contracts.

    ``attempts`` counts committed watchdog queries, whereas ``uses`` counts
    task-repair contracts that were actually selected and admitted.  A failed
    or late search therefore does not consume a finite repair contract, while
    the separate attempt cap still bounds CPU work.
    """
    env._progress_watchdog_task_repair_chain = True
    record = getattr(env, '_progress_watchdog_state', None)
    if record is None:
        reset(env)
        record = env._progress_watchdog_state
    record['max_uses'] = max(int(record.get('max_uses', 1)), int(max_uses))
    record['max_attempts'] = max(int(record.get('max_attempts', 1)), int(max_attempts))
    record['used'] = int(record.get('uses', 0)) >= int(record['max_uses'])
    record['next_tick'] = min(
        int(record.get('next_tick', 0)), int(getattr(env, 'tick', 0)) + 5)


def mark_selected(env):
    """Count one task-repair contract only after it is selected."""
    record = getattr(env, '_progress_watchdog_state', None)
    if record is None:
        reset(env)
        record = env._progress_watchdog_state
    record['uses'] = int(record.get('uses', 0)) + 1
    record['used'] = record['uses'] >= int(record.get('max_uses', 1))
    record['last_selection_tick'] = int(getattr(env, 'tick', 0))


def state(env):
    """Update and return the public task-progress summary."""
    current = float(hypot(*(env.goal[:2] - env.ego[:2])))
    summary = getattr(env, '_progress_watchdog_state', None)
    if summary is None or (int(getattr(env, 'tick', 0)) == 0 and
                           int(summary.get('best_tick', 0)) != 0):
        reset(env)
        summary = env._progress_watchdog_state
    if current < summary['best_distance'] - .003:
        summary['best_distance'] = current
        summary['best_tick'] = int(getattr(env, 'tick', 0))
    return dict(
        distance=current,
        best_distance=float(summary['best_distance']),
        best_tick=int(summary['best_tick']),
        regression=float(current - summary['best_distance']),
        stalled_ticks=int(getattr(env, 'stalled_ticks', 0)),
        attempts=int(summary.get('attempts', 0)),
        max_attempts=int(summary.get('max_attempts', 1)),
        uses=int(summary.get('uses', 0)),
        max_uses=int(summary.get('max_uses', 1)),
        next_tick=int(summary.get('next_tick', 0)),
        chain_enabled=bool(getattr(env, '_progress_watchdog_task_repair_chain', False)),
    )


def trigger(env, *, detected, min_age_tick=0, min_stalled=12, commit=True):
    """Return a one-shot trigger when progress has materially regressed.

    A near-goal overshoot is detected from the best distance plus a small
    regression margin.  A separate longer stagnation branch catches moving
    controllers that keep circling without reaching the task.  The caller
    remains responsible for the phase-specific admission and hard safety
    checks; this helper only decides whether to request a bounded query.
    """
    if not getattr(env, 'progress_watchdog', False):
        return None
    summary = state(env)
    record = env._progress_watchdog_state
    tick = int(getattr(env, 'tick', 0))
    repeat_chain = bool(getattr(env, '_progress_watchdog_task_repair_chain', False))
    if ((record.get('used', False) and not repeat_chain) or
            int(record.get('uses', 0)) >= int(record.get('max_uses', 1)) or
            int(record.get('attempts', 0)) >= int(record.get('max_attempts', 1)) or
            tick < int(record.get('next_tick', 0))):
        return None
    if tick < int(min_age_tick):
        return None
    radius = float(env.cfg['goal_radius'])
    near_goal_overshoot = (
        summary['best_distance'] <= radius + .35 and
        summary['regression'] >= .20 and
        summary['stalled_ticks'] >= 8
    )
    moving_stagnation = (
        summary['stalled_ticks'] >= int(min_stalled) and
        summary['regression'] >= .20
    )
    if not (near_goal_overshoot or moving_stagnation):
        return None
    # Avoid requesting a rescue after the task is already inside the success
    # radius; the base transition will terminate it on the next physical step.
    if summary['distance'] <= radius:
        return None
    candidate = dict(
        reason='progress_watchdog',
        source_tick=tick,
        detected=bool(detected),
        goal_distance=summary['distance'],
        best_goal_distance=summary['best_distance'],
        goal_distance_regression=summary['regression'],
        stalled_ticks=summary['stalled_ticks'],
        hidden_truth_used=False,
        future_service_used=False,
    )
    # A probe may run while an already-admitted prefix is still holding the
    # queue.  It must not consume the one-shot budget before a reserve query
    # can actually be issued; the caller commits only at the real admission
    # point.
    if commit:
        record['attempts'] = int(record.get('attempts', 0)) + 1
        # An ordinary watchdog remains one-shot.  A chain retry is counted as
        # a query attempt here and only becomes a consumed repair contract
        # after the candidate passes selection and admission.
        record['used'] = not repeat_chain
        record['last_trigger'] = dict(summary, source_tick=tick, detected=bool(detected))
        # A selected task-repair prefix may be renewed after its finite
        # contract expires.  Keep the ordinary one-shot behavior unless the
        # chain has already been enabled; the selection path also rearms the
        # first selected prefix below because the trigger itself runs before
        # the candidate is marked as a chain contract.
        record['next_tick'] = tick + 5 if repeat_chain else tick + 1000000
    return candidate
