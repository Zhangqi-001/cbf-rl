"""Re-author a late geometric return only at an unchanged physical queue."""
import numpy as np

from .conditional_return import ConditionalReturnPlan
from src.stage3e.execution import prediction


def renew(env, old):
    age = env.tick - old['source_tick']
    error = env.ego - old['state']
    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
    if (not 1 <= age <= 10 or abs(error).max() > 1e-8 or
            abs(env.current - old['current']).max() > 1e-8 or
            env.belief.detected_ever or old.get('plan') is None):
        return None
    controls = old['plan'].controls.copy()
    if abs(controls[0] - env.current).max() > 1e-8:
        return None
    # This is a new current-tick proposal. It must pass the original independent
    # admission using the ACTUAL current support, even when observations changed.
    path = prediction(env.ego, controls, env.cfg)
    if abs(path - old['plan'].path).max() > 1e-7:
        return None
    plan = ConditionalReturnPlan(env.tick, path, controls, 'conditional_return', old['plan'].first)
    plan.execution_horizon = old['plan'].execution_horizon
    plan.rejoin_detail = dict(old['plan'].rejoin_detail, previous_source_tick=old['source_tick'],
        reauthored_at_tick=env.tick, actual_queue_unchanged=True)
    result = dict(old, source_tick=env.tick, state=env.ego.copy(), current=env.current.copy(),
        support=env.belief.active.copy(), plan=plan,
        selection=dict(old['selection'], late_reference_reauthored=True,
            prior_source_tick=old['source_tick'], reauthored_at_tick=env.tick,
            prior_result_ready_s=old['causal_ready_s'], current_occupancy_recheck_required=True,
            previous_request_not_rewritten=True))
    if 'candidate_plans' in old:
        result.update(candidate_plans=[], candidate_plans_source_tick=env.tick,
            candidate_plans_omitted_after_reauthoring=True,
            training_input_compatible_with_actual_source=False)
        for name in ('training_input', 'geometric_training_input', 'features'):
            result.pop(name, None)
    return result
