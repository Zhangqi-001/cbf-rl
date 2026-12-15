"""Use an arrived geometric seed to propose a new current-queue return.

The old trajectory is not executable after queue drift. Only its turning
commands seed a newly integrated, rate-limited proposal. Current occupancy,
the full static return and the real reference handoff are checked again.
"""
import numpy as np
from types import SimpleNamespace

from .path_braking_recourse import PrefixPlan
from src.stage3e.execution import prediction


def rebuild(env, old):
    age = env.tick - old['source_tick']
    original = old.get('plan')
    detail = getattr(original, 'rejoin_detail', None)
    if (not 1 <= age <= 10 or env.belief.detected_ever or detail is None or
            env.online_reference is None or
            env.tick * env.cfg['dt'] + env.observe_ms / 1000 < old['causal_ready_s']):
        return None
    seed_count = len(original.controls) - int(detail['bridge_ticks'])
    if seed_count < 3:
        return None
    current = env.current.copy()
    # A short original turning phase may already include a useful tracking
    # continuation. These commands may seed a longer NEW prefix, subject to
    # current rate limits and independent reconstruction; no old path is used.
    controls = original.controls[:max(seed_count,min(11,len(original.controls)))].copy()
    controls[0] = current
    rate = np.asarray([env.cfg['a_rate'], env.cfg['k_rate']]) * env.cfg['dt']
    lower = np.asarray([env.cfg['amin'], -env.cfg['kmax']])
    upper = np.asarray([env.cfg['amax'], env.cfg['kmax']])
    for i in range(1, len(controls)):
        controls[i] = np.clip(controls[i], np.maximum(lower, controls[i - 1] - rate),
                              np.minimum(upper, controls[i - 1] + rate))
    env.safety.prepare(env.belief, env.map)
    # The just-scheduled default can still be replaced. The immutable first
    # interval is the physical current input, exactly as final admission uses.
    public=SimpleNamespace(**{name:getattr(env,name) for name in (
        'cfg','mobile_parameters','map','graph','navigator','safety','ego','goal',
        'current','belief','tick','online_reference','online_guide')},scheduled=None)
    from .rejoining_contract_bank import candidate_bank
    selected=None;selected_horizon=None;regenerated=False
    for horizon in (10, 5, 2):
        if horizon + 1 > len(controls):
            continue
        inputs = controls[:horizon + 1].copy()
        path = prediction(env.ego, inputs, env.cfg)
        seed = PrefixPlan(env.tick, path, inputs, 'arrived_turning_seed', original.first)
        check, _, _ = seed.verify(env.safety, env.ego, current, env.belief)
        if not check['valid']:
            continue
        _, candidates, bank = candidate_bank(public, 2, horizon, conditional=True,
            include_features=False, speed_cap=getattr(env, 'return_speed_cap', None),
            seeds_override=[dict(index=int(detail['seed_index']), plan=seed, check=check)])
        if not candidates:
            continue
        selected = candidates[0]
        selected_horizon=horizon
        break
    if selected is None:
        if not getattr(env,'adviser_regenerate_current_bank',False):
            return None
        # The arrived template is only a proposal hint. If its shape is no
        # longer usable, generate current-queue seeds rather than executing
        # that obsolete shape. The caller still charges this work and rejects
        # it at the original admission cutoff or physical dispatch deadline.
        horizon=10
        _,candidates,bank=candidate_bank(public,2,horizon,conditional=True,
            include_features=False,speed_cap=getattr(env,'return_speed_cap',None))
        if not candidates:
            return None
        selected,selected_horizon,regenerated=candidates[0],horizon,True
    plan=selected['plan']
    drift=env.ego-old['state']
    drift[2]=(drift[2]+np.pi)%(2*np.pi)-np.pi
    plan.rejoin_detail.update(previous_source_tick=old['source_tick'],
        reauthored_at_tick=env.tick,actual_queue_unchanged=False,
        seed_horizon=selected_horizon,current_seed_bank_regenerated=regenerated,
        old_trajectory_executed=False)
    result = dict(old,choice=1,option=selected['index'],bank=bank,
        source_tick=env.tick,state=env.ego.copy(),current=current,
        support=env.belief.active.copy(),plan=plan,
        selection=dict(old['selection'],selected=1,late_reference_reauthored=True,
            drifted_queue_seed_reconstruction=True,prior_source_tick=old['source_tick'],
            reauthored_at_tick=env.tick,source_state_drift=drift.tolist(),
            prior_result_ready_s=old['causal_ready_s'],seed_horizon=selected_horizon,
            current_seed_bank_regenerated=regenerated,
            full_static_return_rechecked=True,reference_handoff_rechecked=True,
            current_occupancy_recheck_required=True,old_trajectory_executed=False,
            previous_request_not_rewritten=True,old_model_prediction_not_used=True))
    if 'candidate_plans' in old:
        # Export the newly authored current-queue plans. Old neural inputs
        # describe a different source and cannot label this executed action.
        result.update(candidate_plans=[candidate['plan'] for candidate in candidates],
            candidate_plans_source_tick=env.tick,
            training_input_compatible_with_actual_source=False)
        for name in ('training_input', 'geometric_training_input', 'features'):
            result.pop(name, None)
    return result
