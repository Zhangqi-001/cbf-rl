"""Encode received, retained controller memory without inspecting a solver result.

These are finite-plan remainders and known retry/expiry counters. They are not
certificates and do not replace a current-observation safety recheck.
"""
import numpy as np

from .recourse_option_data import descriptor


GLOBAL_NAMES = [
    'flow_admitted_once', 'flow_retention_remaining', 'source_forecast_present',
    'source_forecast_age', 'mobile_retry_remaining', 'goal_retry_remaining',
    'previous_selected_finite', 'previous_deadline_miss',
]
PLAN_META = ['present', 'source_age', 'remaining_intervals',
             'queue_error', 'state_error', 'goal_remaining']
CONTEXT_NAMES = GLOBAL_NAMES + [f'{kind}_{name}'
    for kind in ['flow', 'goal']
    for name in PLAN_META + [f'descriptor_{i}' for i in range(63)]]


def lawful_context(env, view):
    """Read only memory already owned by the common controller at this root."""
    tick = view.tick
    forecast = env.source_forecast_tick
    previous = env.last_timing or {}
    values = [
        float(env.flow_admitted_once), np.clip(env.commit_end-tick, 0, 100)/100.,
        float(forecast is not None),
        0. if forecast is None else np.clip(tick-forecast, 0, 100)/100.,
        np.clip(env.mobile_next_search-tick, 0, 10)/10.,
        np.clip(env.task_goal_next_search-tick, 0, 10)/10.,
        float(previous.get('selected_finite', False)),
        float(previous.get('executor_deadline_miss', False)),
    ]
    detail = {}
    for kind, plan in [('flow', env.committed_flow), ('goal', env.mobile_plan)]:
        if plan is None:
            values.extend(np.zeros(69))
            detail[kind] = dict(present=False)
            continue
        i = tick-plan.tick
        assert 0 <= i < len(plan.controls)
        path, controls = plan.path[i:], plan.controls[i:]
        assert len(path) == len(controls)+1
        error = np.asarray(path[0])-view.ego
        error[2] = (error[2]+np.pi) % (2*np.pi)-np.pi
        queue_error = float(abs(controls[0]-view.current).max())
        state_error = float(abs(error).max())
        goal_remaining = (plan.tick+plan.goal_offset-tick
                          if hasattr(plan, 'goal_offset') else 0)
        # No occupancy evaluation or exact safety label is supplied as input.
        d = descriptor(view, path, controls, dict(finite=False, static=0., full=0.))
        d[58:61] = 0.
        values.extend([1., np.clip(i, 0, 100)/100.,
            np.clip(len(controls), 0, 100)/100., np.clip(queue_error, 0, 10)/10.,
            np.clip(state_error, 0, 10)/10., np.clip(goal_remaining, -100, 100)/100.])
        values.extend(d)
        detail[kind] = dict(present=True, source_tick=plan.tick,
            absolute_end_tick=plan.end_tick, remaining_intervals=len(controls),
            queue_error=queue_error, state_error=state_error,
            goal_remaining=goal_remaining)
    result = np.asarray(values, np.float32)
    assert len(result) == len(CONTEXT_NAMES) == 146
    assert np.isfinite(result).all()
    return result, detail
