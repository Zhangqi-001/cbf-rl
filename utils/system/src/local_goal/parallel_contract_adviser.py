"""Independent candidate computation with bounded, same-queue admission.

The adviser never owns dispatch. It describes the feedback actually prepared
by the executor, and its result is optional before a fixed admission cutoff.
Measured work runs in a real CPU process; evaluation remains an event servo.
"""
from contextlib import contextmanager
from copy import copy, deepcopy
import multiprocessing as mp
import pickle
from time import perf_counter
from types import SimpleNamespace
import traceback

import cloudpickle
import numpy as np

from .execution_default_contract import ExecutionDefaultProactiveEnv


PUBLIC_FIELDS = (
    'cfg', 'mobile_parameters', 'map', 'graph', 'navigator', 'safety', 'ego',
    'goal', 'current', 'scheduled', 'belief', 'tick', 'observe_cached', 'nominal',
    'current_observation_tick', 'prefix_plan', 'prefix_until', 'online_reference',
    'online_guide', 'online_detail', 'last_timing', 'stalled_ticks', 'observe_ms',
    'last_status', 'mobile_settings',
)
DYNAMIC_FIELDS = (
    'ego', 'goal', 'current', 'scheduled', 'tick', 'observe_cached', 'nominal',
    'current_observation_tick', 'prefix_plan', 'prefix_until', 'online_reference',
    'online_detail', 'last_timing', 'stalled_ticks', 'observe_ms', 'last_status',
)
SAFETY_CACHED = {
    'cfg', 'navigator', 'map', 'occupancy', 'trees', 'qp', 'proposal',
    'lookout', 'lookout_routes', 'forecast_cache', 'successor_cache', 'qp_cache',
    'viewpoints', 'view_visibility',
}

# Early yield is an optional intervention.  Retain a confidently successful
# default queue rather than spending its time budget on a longer maneuver.
# This threshold is a learned-outcome gate, not a hidden-state or safety
# shortcut; the geometric admission checks remain unchanged.
ANTICIPATORY_DEFAULT_SUCCESS_FLOOR = .60
# A preserved observed prefix should remain the factual default when its
# paired outcome head already assigns it a meaningful success probability.
# This stabilizes the handoff against one-tick timing shifts; contact crises
# still enter through the explicit risk gate below.
OBSERVED_DEFAULT_SUCCESS_FLOOR = .55
# A severe learned contact crisis is the only regime in which the
# conservative-first tie break is allowed to override the contact-first
# sidebank policy.  This keeps the intervention narrow and timing-invariant.
CONTACT_CRISIS_SUCCESS_FLOOR = .01
CONTACT_CRISIS_CONTACT_FLOOR = .90
CONTACT_ESCAPE_MAX_PREDICTED_CONTACT = .60


def pending_clock(env):
    p = env.pending
    return None if p is None else {k: p[k] for k in ('observation_tick', 'apply_tick')}


def public_context(env):
    public = SimpleNamespace(**{k: getattr(env, k) for k in PUBLIC_FIELDS})
    public.current_reserve_trigger = getattr(env, 'current_reserve_trigger', None)
    public.reserve_task_policy = getattr(env, 'reserve_task_policy', False)
    public.pending = pending_clock(env)
    public.last_timing = dict(executor_deadline_miss=env.last_timing.get('executor_deadline_miss', False))
    public.scheduled = None if env.scheduled is None else dict(control=env.scheduled['control'])
    public.safety = copy(env.safety)
    if getattr(env,'adviser_lean_return_transport',False):
        # The feature-free geometric return never invokes forecast-route
        # feedback. This multi-megabyte derived cache is not an input to it.
        assert getattr(env,'adviser_candidate_kind',None) in (
            'conditional_return_fast','observed_prefix_fast','observed_goal_program','observed_goal_program_stopping','observed_goal_or_prefix')
        public.safety.__dict__.pop('_chain_forecast',None)
    # Derived occupancy can be rebuilt exactly from the public support. Avoid
    # transporting the much larger history of KD trees and numerical caches.
    public.safety.occupancy, public.safety.trees = None, {}
    for name in ('forecast_cache', 'successor_cache', 'qp_cache'):
        setattr(public.safety, name, {})
    public.execution_default_enabled = public.ready_planner_enabled = True
    public.fast_heading_enabled = getattr(env, 'fast_heading_enabled', False)
    public.diverse_return_candidates=getattr(env,'diverse_return_candidates',False)
    public.continuous_return_candidates=getattr(env,'continuous_return_candidates',False)
    public.control_blas_threads=getattr(env,'control_blas_threads',None)
    public.goal_program_renew_after_stop=getattr(env,'goal_program_renew_after_stop',False)
    public.goal_program_speed_reserve=getattr(env,'goal_program_speed_reserve',False)
    public.goal_program_reserve_preference=getattr(
        env, 'goal_program_reserve_preference', False)
    public.contact_risk_gate = bool(getattr(env, 'contact_risk_gate', False))
    public.contact_risk_conservative_first = bool(
        getattr(env, 'contact_risk_conservative_first', False))
    public.contact_risk_eager_quantile_sidebank = bool(
        getattr(env, 'contact_risk_eager_quantile_sidebank', False))
    public.contact_risk_lazy_quantile_sidebank = bool(
        getattr(env, 'contact_risk_lazy_quantile_sidebank', False))
    public.contact_risk_escape_relaxed = bool(
        getattr(env, 'contact_risk_escape_relaxed', False))
    public.contact_risk_pre_detection = bool(
        getattr(env, 'contact_risk_pre_detection', False))
    public.contact_risk_contact_floor = float(
        getattr(env, 'contact_risk_contact_floor', .70))
    public.contact_risk_success_limit = float(
        getattr(env, 'contact_risk_success_limit', .20))
    public.contact_risk_pre_detection_static_margin_limit = float(
        getattr(env, 'contact_risk_pre_detection_static_margin_limit', .35))
    public.contact_risk_pre_detection_min_success = float(
        getattr(env, 'contact_risk_pre_detection_min_success', .25))
    public.contact_risk_pre_detection_conservative_limit = float(
        getattr(env, 'contact_risk_pre_detection_conservative_limit', .40))
    public.contact_risk_pre_detection_force_index = getattr(
        env, 'contact_risk_pre_detection_force_index', None)
    public.contact_risk_pre_detection_extreme_distance = float(
        getattr(env, 'contact_risk_pre_detection_extreme_distance', 1.5))
    if float(getattr(env, 'contact_risk_conservative_limit', .40)) != .40:
        public.contact_risk_conservative_limit = float(
            env.contact_risk_conservative_limit)
    if getattr(env, 'contact_risk_negative_probe', False):
        public.contact_risk_negative_probe = True
    if getattr(env, 'contact_risk_negative_probe_soft', False):
        public.contact_risk_negative_probe_soft = True
    public.goal_program_moving_renewal=getattr(env,'goal_program_moving_renewal',False)
    public.goal_program_force_prefix_fallback=getattr(env,'goal_program_force_prefix_fallback',False)
    public.observed_terminal_risk_cost=getattr(env,'observed_terminal_risk_cost',0.)
    # Experiment manifests contain evaluator cases and random seeds. They are
    # unnecessary for all online queries; replace every shared cfg reference.
    cfg = {k: v for k, v in env.cfg.items() if not any(word in k for word in
        ('seed', 'cases', 'clock_path', 'branch_data_maps', 'source_sha256'))}
    return deepcopy(public, {id(env.cfg): cfg})


def dynamic_packet(env):
    fields = {k: getattr(env, k) for k in DYNAMIC_FIELDS}
    fields['current_reserve_trigger'] = getattr(env, 'current_reserve_trigger', None)
    fields['reserve_task_policy'] = getattr(env, 'reserve_task_policy', False)
    fields['contract_version_override'] = float(getattr(env, 'contract_version_override', 2.))
    fields['goal_prefix_fallback_allowed'] = not bool(getattr(env, 'honor_return_continuation', False)
        and getattr(env, 'return_continuation_commitment', None))
    fields['counterfactual_match_selection_work'] = getattr(env, 'counterfactual_match_selection_work', False)
    fields['export_candidate_plans'] = getattr(env, 'export_candidate_plans', False)
    fields['goal_program_force_prefix_fallback'] = getattr(env, 'goal_program_force_prefix_fallback', False)
    if getattr(env, 'progress_watchdog_force_prefix', False):
        fields['progress_watchdog_force_prefix'] = True
    trigger = getattr(env, 'current_reserve_trigger', None)
    robust_window = (isinstance(trigger, dict) and
        int(trigger.get('braking_ticks', 999)) <= 7 and
        float(trigger.get('reserve_distance', -np.inf)) >= 1.75 and
        float(trigger.get('previous_prefix_end_dynamic_margin', -np.inf)) >= 2.80)
    if (getattr(env, 'anticipatory_yield_robust_gate', False) and
            robust_window):
        # Add the switch only to an eligible reserve packet.  Ineligible
        # packets remain byte-for-byte compatible with the frozen protocol.
        fields['_anticipatory_yield_robust_gate_once'] = True
    # The previous execution context only reads its deadline flag.
    fields['last_timing'] = dict(executor_deadline_miss=env.last_timing.get('executor_deadline_miss', False))
    fields['scheduled'] = None if env.scheduled is None else dict(control=env.scheduled['control'])
    safety = {k: v for k, v in vars(env.safety).items() if k not in SAFETY_CACHED}
    if getattr(env,'adviser_lean_return_transport',False):
        assert getattr(env,'adviser_candidate_kind',None) in (
            'conditional_return_fast','observed_prefix_fast','observed_goal_program','observed_goal_program_stopping','observed_goal_or_prefix')
        safety.pop('_chain_forecast',None)
    route = env.safety.lookout
    lookout = None if route is None else dict(goal=route.goal, cost=route.cost, waypoints=route.waypoints)
    return dict(fields=fields, pending=pending_clock(env),
        belief={k: v for k, v in vars(env.belief).items() if k not in ('cfg', 'graph')},
        safety=safety, lookout=lookout)


def apply_packet(public, packet):
    public.__dict__.update(packet['fields'])
    public.pending = packet['pending']
    public.belief.__dict__.update(packet['belief'])
    public.safety.__dict__.update(packet['safety'])
    route = packet['lookout']
    if route is None:
        public.safety.lookout = None
    else:
        public.safety.lookout = copy(public.navigator)
        public.safety.lookout.__dict__.update(route)
    public.safety.occupancy = None
    public.safety.trees = {}


def candidate_inputs(public, horizon=10, kind='prefix', maximum=6, speed_cap=None):
    from .fast_contract_bank import candidate_bank
    from .current_recourse_features import controller_features
    from .critical_contract_value import context
    if kind == 'observed_goal_or_prefix':
        from .goal_or_prefix_adviser import candidate_inputs as hybrid_inputs
        return hybrid_inputs(public, horizon, maximum, speed_cap)
    if kind in ('observed_goal_program', 'observed_goal_program_stopping'):
        from .mobile_admission import lawful_view
        from .observed_goal_program import propose
        current = public.scheduled['control'] if public.scheduled is not None else public.current
        view = lawful_view(public, public.ego, current, public.belief)
        plan, detail = propose(view, public.online_reference,
            stopping_backup=kind == 'observed_goal_program_stopping',
            speed_reserve=getattr(public,'goal_program_speed_reserve',False),
            moving_renewal=getattr(public,'goal_program_moving_renewal',False),
            prefer_speed_reserve=getattr(
                public, 'goal_program_reserve_preference', False))
        if plan is not None:
            plan.renew_after_stop = getattr(public, 'goal_program_renew_after_stop', False)
        proposals = [] if plan is None else [dict(index=detail['chosen'], plan=plan)]
        bank = dict(total=detail.get('candidates', 0), valid=len(proposals),
            selected=[] if plan is None else [detail['chosen']], goal_program=detail,
            hidden_truth_used=False)
        goal_parameters = np.asarray(detail.get('parameters', [np.inf, np.inf]),
                                     dtype=float).ravel()
        original_goal_parameters = np.asarray(detail.get(
            'original_parameters', goal_parameters), dtype=float).ravel()
        original_static_margin = float(detail.get(
            'original_static_margin', detail.get('static_margin', -np.inf)))
        committed_input = np.asarray(detail.get(
            'actual_committed_input', [0., 0.]), dtype=float).ravel()
        shadow_goal = bool(
            plan is not None and not detail.get('dynamic_certificate', False) and
            original_static_margin < .15 and
            original_goal_parameters.size >= 2 and
            float(original_goal_parameters[1]) <= .80 + 1e-8 and
            committed_input.size >= 2 and
            (abs(float(committed_input[1])) >= .50 or
             abs(float(committed_input[0])) >= 1.00))
        if shadow_goal:
            _, shadow_candidates, shadow_bank = candidate_bank(
                public, maximum, horizon, include_features=False)
            if shadow_candidates:
                shadow_candidates = [dict(candidate,
                    index=-3000 - int(candidate['index']))
                    for candidate in shadow_candidates]
                proposals.extend(shadow_candidates)
                bank.update(goal_program_shadow_prefix=True,
                    goal_program_shadow_candidate_indices=[
                        int(candidate['index']) for candidate in shadow_candidates],
                    advice_kind='observed_prefix_fast')
                for key in ('_contact_escape_candidates', '_contact_escape_paths',
                            '_contact_escape_controls', '_contact_escape_indices',
                            'contact_escape_extremes'):
                    if key in shadow_bank:
                        bank[key] = shadow_bank[key]
        return None, proposals, bank
    if kind == 'observed_prefix_fast':
        # The progress watchdog may request the same public-prefix generator
        # before the first hidden actor is detected.  Its explicit fallback
        # flag is the admission witness; no hidden truth is inferred here.
        assert (public.belief.detected_ever or
                getattr(public, 'goal_program_force_prefix_fallback', False))
        return candidate_bank(public, maximum, horizon, include_features=False)
    if kind in ('conditional_return', 'conditional_return_fast'):
        reserve_trigger = getattr(public, 'current_reserve_trigger', None)
        if (kind == 'conditional_return_fast' and isinstance(reserve_trigger, dict)
                and reserve_trigger.get('anticipation_only', False)):
            # Early reserve queries use the continuous, observation-conditioned
            # yield bank. The ordinary return bank remains the route for a
            # physical-boundary query and for late continuations.
            from .mobile_admission import lawful_view
            from .occlusion_yield import candidate_bank as yield_bank
            current = (public.scheduled['control']
                if public.scheduled is not None else public.current)
            view = lawful_view(public, public.ego, current, public.belief)
            proposals, detail = yield_bank(view, max(maximum, 8), dwell_ticks=5)
            detail.update(advice_kind='conditional_return_fast',
                anticipatory_yield=True, early_query_source_tick=public.tick,
                hidden_truth_used=False)
            return None, proposals, detail
        from .rejoining_contract_bank import candidate_bank
        if getattr(public,'continuous_return_candidates',False):
            assert kind == 'conditional_return_fast'
            from .continuous_return_bank import candidate_bank
        state, candidates, bank = candidate_bank(public, maximum, horizon, conditional=True,
            include_features=kind != 'conditional_return_fast',speed_cap=speed_cap,
            diverse=getattr(public,'diverse_return_candidates',False))
        if kind == 'conditional_return_fast':
            return None, candidates, bank
        # The actually scheduled default is supplied later. Do not compute an
        # unused alternative controller preview as a source feature.
        controller = np.zeros(150, np.float32)
    else:
        assert kind == 'prefix'
        state, candidates, bank = candidate_bank(public, 6, horizon)
        controller = controller_features(public)
    state = np.r_[state, controller, context(public)].astype(np.float32)
    return state, candidates, bank


def score_default(public, selector, state, candidates, default, forced=None, kind='prefix'):
    if kind in ('conditional_return_fast','observed_prefix_fast','observed_goal_program','observed_goal_program_stopping'):
        assert forced is not None
        choice = int(forced)
        assert 0 <= choice <= len(candidates)
        return dict(choice=choice, selection=dict(selected=choice,
            old_model_prediction_not_used=True, unused_neural_features_skipped=True,
            default_already_scheduled=True),
            plan=None if not choice else candidates[choice - 1]['plan'],
            option=-1 if not choice else candidates[choice - 1]['index'], features=None)
    from .current_recourse_features import option_features
    plan = default['plan']
    descriptor = state[471:546] if plan is None else option_features(public, plan.path, plan.controls)
    preview = np.r_[descriptor, 0. if plan is None else (len(plan.controls) - 1) / 46.,
                    float(plan is not None)].astype(np.float32)
    features = np.r_[state, preview].astype(np.float32)
    if kind == 'conditional_return':
        features[471:621] = np.tile(descriptor, 2)
    if kind == 'conditional_return' and forced is not None:
        choice, selection = int(forced), dict(selected=int(forced),
            factual_forced_choice=True, old_model_prediction_not_used=True,
            actual_default_only_features=True)
    else:
        choice, selection = selector.choose(features, [c['descriptor'] for c in candidates])
    return dict(choice=choice, selection=selection, plan=None if not choice else candidates[choice - 1]['plan'],
                option=-1 if not choice else candidates[choice - 1]['index'], features=features)


def learned_return_inputs(public,candidates):
    """Only compute neural inputs when this critic actually chooses a return."""
    from .current_recourse_features import state_features,option_features
    from .critical_contract_value import context
    state=np.r_[state_features(public),np.zeros(150,np.float32),context(public)].astype(np.float32)
    for candidate in candidates:
        candidate['descriptor']=option_features(public,candidate['plan'].path,candidate['plan'].controls)
    return state


def adviser_worker(connection, initial, model_root, pessimism, threshold, candidate_kind='prefix', maximum=6,
                   choice_rule='learned', speed_cap=None):
    try:
        import torch
        from .exact_cache import install
        from .paired_contract_outcome import Selector
        torch.set_num_threads(1)
        install()
        public = cloudpickle.loads(initial)
        if getattr(public,'control_blas_threads',None) is not None:
            from .control_cpu_threads import limit
            limit(public.control_blas_threads)
        if getattr(public, 'fast_heading_enabled', False):
            from .fast_heading_guide import install as install_heading
            install_heading()
        selector = None
        learned_return=((candidate_kind=='conditional_return_fast' and choice_rule=='learned_return') or
                        (candidate_kind=='observed_prefix_fast' and choice_rule=='learned_observed'))
        selector_needed = (learned_return or candidate_kind in (
            'observed_goal_program', 'observed_goal_program_stopping'))
        if candidate_kind not in ('conditional_return_fast','observed_prefix_fast','observed_goal_program','observed_goal_program_stopping') or selector_needed:
            selector = Selector(model_root, device='cpu', pessimism=pessimism, threshold=threshold)
            selector.bind(public)
        # Initialization and native/model warmup precede timed evaluation.
        warm = deepcopy(public)
        warm.belief.active = np.empty(0, int)
        warm.belief.memory = np.empty(0, int)
        warm.belief.expiry = np.zeros_like(warm.belief.expiry)
        warm.belief.detected_ever = candidate_kind in (
            'observed_prefix_fast', 'observed_goal_program', 'observed_goal_program_stopping', 'observed_goal_or_prefix')
        candidate_inputs(warm, kind=candidate_kind, maximum=maximum, speed_cap=speed_cap)
        if candidate_kind == 'observed_goal_or_prefix':
            _, proposals, _ = candidate_inputs(warm, kind='observed_prefix_fast', maximum=maximum)
            learned_return_inputs(warm, proposals)
        del warm
        connection.send(dict(ready=True))
        while True:
            request = connection.recv_bytes()
            if request == b'close':
                break
            began = perf_counter()
            packet = pickle.loads(request)
            if isinstance(packet, dict) and packet.get('_task_repair_request'):
                try:
                    from .nonholonomic_task_path import plan as static_plan
                    repaired, _, detail = static_plan(
                        public.map, packet['state'], packet['goal'], public.cfg,
                        packet['guide'], settings=packet['settings'],
                        initial_control=packet['control'])
                    connection.send_bytes(pickle.dumps(dict(
                        _task_repair_result=True,
                        source_tick=packet['source_tick'],
                        target_tick=packet['target_tick'],
                        target_state=packet['target_state'],
                        target_control=packet['target_control'],
                        reference_token=packet['reference_token'],
                        reference=None if repaired is None else np.asarray(repaired),
                        detail=detail, error=None), protocol=5))
                except Exception as exc:
                    connection.send_bytes(pickle.dumps(dict(
                        _task_repair_result=True,
                        source_tick=packet.get('source_tick'),
                        target_tick=packet.get('target_tick'),
                        target_state=packet.get('target_state'),
                        target_control=packet.get('target_control'),
                        reference_token=packet.get('reference_token'),
                        reference=None, detail=None, error=repr(exc)), protocol=5))
                continue
            apply_packet(public, packet)
            state, candidates, bank = candidate_inputs(public, packet.get('horizon', 10), candidate_kind, maximum, speed_cap)
            advice_kind = bank.get('advice_kind', candidate_kind)
            contact_gate = bool(getattr(public, 'contact_risk_gate', False) and
                                getattr(public.belief, 'detected_ever', False))
            escape_candidates = bank.pop('_contact_escape_candidates', [])
            escape_paths = bank.pop('_contact_escape_paths', None)
            escape_controls = bank.pop('_contact_escape_controls', None)
            escape_indices = bank.pop('_contact_escape_indices', [])
            trigger_for_pre_gate = getattr(public, 'current_reserve_trigger', None)
            pre_detection_active = bool(
                getattr(public, 'contact_risk_pre_detection', False) and
                not bool(getattr(public.belief, 'detected_ever', False)))
            pre_gate_distance_ok = (isinstance(trigger_for_pre_gate, dict) and
                float(trigger_for_pre_gate.get('reserve_distance', -np.inf)) >= float(
                    getattr(public, 'contact_risk_pre_detection_extreme_distance', 1.5)))
            pre_gate_allowed = bool(
                pre_detection_active and
                pre_gate_distance_ok and
                (escape_candidates or (escape_paths is not None and escape_indices)))
            contact_gate = bool(contact_gate or pre_gate_allowed)
            if escape_candidates:
                bank['contact_escape_candidate_indices'] = [
                    int(candidate['index']) for candidate in escape_candidates]
            hybrid = (candidate_kind == 'observed_goal_or_prefix' or
                bool(bank.get('goal_program_shadow_prefix', False)))
            forced_prefix_fallback = bool(packet['fields'].get('goal_program_force_prefix_fallback', False)
                or bank.get('forced_after_goal_rejection', False))
            request_learned = learned_return or (hybrid and advice_kind == 'observed_prefix_fast')
            pre_detection_escape_context = bool(
                pre_gate_allowed)
            if request_learned:
                state=learned_return_inputs(public,candidates)
            bank_done = perf_counter()
            prepared_input = None
            if candidate_kind == 'conditional_return' and packet.get('forced_choice') is not None:
                from .precise_contract_context import occupancy_context
                from .joint_contract_actor_critic import motion_context
                prepared_input = dict(source_points=occupancy_context(public), motion=motion_context(public))
            default = pickle.loads(connection.recv_bytes())
            if default is None:
                connection.send(dict(cancelled=True))
                continue
            forced = packet.get('forced_choice')
            override = forced
            if forced_prefix_fallback and forced is None and candidates:
                def fallback_margin(candidate):
                    check = candidate.get('check', {})
                    immediate = check.get('immediate', -1e9)
                    full = check.get('full', -1e9)
                    static = check.get('static', -1e9)
                    task = 1e9
                    try:
                        endpoint = np.asarray(candidate['plan'].path[-1:])
                        task = float(public.online_guide.query(endpoint)[0])
                    except Exception:
                        pass
                    return (float(immediate), float(full), float(static), -task,
                        -float(candidate.get('index', 0)))
                escape_extremes = [int(index) for index in
                    bank.get('contact_escape_extremes', [])]
                extreme_positions = [j for j, candidate in enumerate(candidates)
                    if int(candidate.get('index', -1)) in set(escape_extremes)]
                if (extreme_positions and escape_extremes and
                        int(getattr(public, 'tick', 0)) <= 50):
                    # Early detection can invalidate the ordinary fallback
                    # ranking before the reserve contract has settled.  The
                    # last checked sidebank endpoint is the explicit escape
                    # witness for this short handoff window; later queries
                    # keep the margin-ranked ordinary fallback.
                    preferred_index = escape_extremes[-1]
                    preferred_positions = [j for j in extreme_positions
                        if int(candidates[j].get('index', -1)) == preferred_index]
                    override = 1 + (preferred_positions[0] if preferred_positions
                        else max(extreme_positions, key=lambda j: fallback_margin(candidates[j])))
                else:
                    override = 1 + max(range(len(candidates)),
                        key=lambda j: fallback_margin(candidates[j]))
            elif (choice_rule == 'task_first' or hybrid) and forced is None and not request_learned:
                reserve_trigger = getattr(public, 'current_reserve_trigger', None)
                reserve_ratio = -1.
                if isinstance(reserve_trigger, dict):
                    reserve_ratio = float(reserve_trigger.get(
                        'previous_prefix_end_dynamic_margin', -1.)) / max(
                            float(reserve_trigger.get('reserve_distance', 1.)), 1e-6)
                if (candidate_kind in ('conditional_return', 'conditional_return_fast') and
                        getattr(public, 'reserve_task_policy', False) and
                        bank.get('full_dynamic_return_verified') is False and
                        bank.get('dynamic_valid', 0) == 0 and len(candidates) > 1 and
                        reserve_ratio >= .95):
                    # With no full dynamic return, the first task-ranked
                    # prefix can terminate the task without a viable handoff.
                    # Use the second checked prefix as a deterministic
                    # counterfactual branch; it preserves the same safety
                    # admission and avoids relaxing the dispatch deadline.
                    best_dynamic = bank.get('best_dynamic_margin')
                    # A materially negative full dynamic margin means that
                    # the counterfactual is only a short-window witness. Keep
                    # the actual default in that case; accepting it here can
                    # hand the controller into a conservative stop before
                    # the first public detection. Small negative margins are
                    # retained because the established branch remains
                    # executable after its short recheck.
                    override = (0 if best_dynamic is not None and
                                float(best_dynamic) < -.05 else 2)
                else:
                    override = 1 if candidates else 0
            healthy_default = bool(hybrid and request_learned and not forced_prefix_fallback and
                not default.get('learned_prefix_fallback_eligible', True))
            if healthy_default:
                override = 0
            scored = score_default(public,selector,state,candidates,default,override,
                'conditional_return' if request_learned else advice_kind)
            best_dynamic = bank.get('best_dynamic_margin')
            pre_detection_dynamic_abstain = bool(
                not getattr(public.belief, 'detected_ever', False) and
                candidate_kind in ('conditional_return', 'conditional_return_fast') and
                getattr(public, 'reserve_task_policy', False) and
                bank.get('full_dynamic_return_verified') is False and
                bank.get('dynamic_valid', 0) == 0 and
                best_dynamic is not None and float(best_dynamic) < -.05)
            if pre_detection_dynamic_abstain and forced is None:
                scored.update(choice=0, plan=None, option=-1)
                scored['selection'].update(
                    pre_detection_dynamic_margin_abstained=True,
                    pre_detection_dynamic_margin=float(best_dynamic),
                    pre_detection_dynamic_margin_floor=-.05,
                    pre_detection_pre_gate_choice=int(
                        scored['selection'].get('selected', 0)))
                scored['selection']['selected'] = 0
            risk_scored = scored
            risk_override = override
            if (pre_detection_escape_context and (forced_prefix_fallback or
                    healthy_default) and
                    request_learned and selector is not None and forced is None):
                # Goal-program fallback normally bypasses the learned head.  In
                # the explicit pre-detection escape experiment, retain that
                # fallback as the default but obtain a shadow outcome estimate
                # so a verified side-bank escape can still be admitted when the
                # fallback itself is contact-dominated.
                risk_scored = score_default(
                    public, selector, state, candidates, default, None,
                    'conditional_return')
                risk_override = None
            pre_detection_static_crisis = bool(
                pre_detection_escape_context and
                getattr(public, 'contact_risk_pre_detection', False) and
                bank.get('contact_risk_pre_detection_materialized', False) and
                bank.get('best_static_margin') is not None and
                float(bank.get('best_static_margin')) <= float(getattr(
                    public, 'contact_risk_pre_detection_static_margin_limit', .35)) and
                isinstance(getattr(public, 'current_reserve_trigger', None), dict) and
                float(getattr(public, 'current_reserve_trigger').get(
                    'reserve_distance', -np.inf)) >= float(getattr(
                        public, 'contact_risk_pre_detection_extreme_distance', 1.5)))
            escape_candidate_positions = set()
            negative_probe_positions = set()
            forced_pre_detection_choice = False
            if (contact_gate and (escape_candidates or
                                  (escape_paths is not None and escape_indices)) and
                    ((hybrid and advice_kind == 'observed_prefix_fast' and
                      request_learned and not healthy_default) or
                     pre_detection_escape_context) and
                    forced is None and
                    (not forced_prefix_fallback or pre_detection_escape_context)):
                base_probabilities = risk_scored.get('selection', {}).get(
                    'outcome_probability', [])
                if base_probabilities:
                    base_probability = np.asarray(base_probabilities[0], dtype=float)
                    if (base_probability.shape[0] >= 4 and
                            (pre_detection_static_crisis or (
                                base_probability[0] < float(getattr(
                                    public, 'contact_risk_success_limit', .20)) and
                                base_probability[1] >= float(getattr(
                                    public, 'contact_risk_contact_floor', .70))))):
                        if not escape_candidates and escape_paths is not None:
                            escape_candidates = [dict(
                                index=int(index),
                                path=np.asarray(escape_paths)[:, int(index)].copy(),
                                controls=np.asarray(escape_controls)[:, int(index)].copy())
                                for index in escape_indices]
                        from .path_braking_recourse import PrefixPlan
                        prepared_escape_candidates = []
                        rejected_negative_probe = []
                        valid_negative_probe_indices = []
                        current_control = (public.scheduled['control']
                            if public.scheduled is not None else public.current)
                        for raw_candidate in escape_candidates:
                            if 'plan' in raw_candidate:
                                prepared_escape_candidates.append(raw_candidate)
                                continue
                            if (getattr(public, 'contact_risk_negative_probe', False) and
                                    not getattr(public, 'progress_watchdog_force_prefix', False)):
                                from .rejoining_contract_bank import negative_observation_probe
                                negative_probe = negative_observation_probe(
                                    public, raw_candidate['path'])
                                if not negative_probe.get(
                                        'valid_under_all_negative_observations', False):
                                    rejected_negative_probe.append(int(raw_candidate['index']))
                                    if not getattr(public,
                                                   'contact_risk_negative_probe_soft', False):
                                        continue
                                else:
                                    valid_negative_probe_indices.append(
                                        int(raw_candidate['index']))
                            plan = PrefixPlan(
                                public.tick, raw_candidate['path'],
                                raw_candidate['controls'],
                                'contact_risk_escape_counterfactual',
                                str(raw_candidate['index']))
                            check, exact, _ = plan.verify(
                                public.safety, public.ego, current_control,
                                public.belief)
                            if not check.get('valid', False):
                                continue
                            plan.path = exact.copy()
                            prepared_escape_candidates.append(dict(
                                index=raw_candidate['index'], plan=plan,
                                check=check))
                        escape_candidates = prepared_escape_candidates
                        if escape_candidates:
                            escape_candidate_positions = set(range(
                                len(candidates),
                                len(candidates) + len(escape_candidates)))
                            if (getattr(public, 'contact_risk_negative_probe_soft', False)
                                    and valid_negative_probe_indices):
                                negative_probe_positions = {
                                    position for position, candidate in enumerate(
                                        escape_candidates, start=len(candidates))
                                    if int(candidate['index']) in valid_negative_probe_indices}
                            candidates.extend(escape_candidates)
                            state = learned_return_inputs(public, candidates)
                            scored = score_default(
                                public, selector, state, candidates, default, risk_override,
                                'conditional_return')
                            force_index = getattr(
                                public, 'contact_risk_pre_detection_force_index', None)
                            if pre_detection_static_crisis and force_index is not None:
                                forced_positions = [j for j, candidate in enumerate(candidates)
                                    if int(candidate.get('index', -999999)) == int(force_index)]
                                if forced_positions:
                                    forced_position = forced_positions[0]
                                    scored.update(
                                        choice=forced_position + 1,
                                        plan=candidates[forced_position]['plan'],
                                        option=candidates[forced_position]['index'])
                                    scored['selection'].update(
                                        contact_risk_pre_detection_forced_index=int(force_index),
                                        contact_risk_pre_detection_forced_position=forced_position)
                                    forced_pre_detection_choice = True
                            if (pre_detection_static_crisis and
                                    not forced_pre_detection_choice):
                                trigger = getattr(public, 'current_reserve_trigger', None)
                                reserve_distance = (float(trigger.get('reserve_distance', -np.inf))
                                    if isinstance(trigger, dict) else -np.inf)
                                if reserve_distance >= float(getattr(
                                        public, 'contact_risk_pre_detection_extreme_distance', 1.5)):
                                    extremes = bank.get('contact_escape_extremes', [])
                                    preferred_index = (extremes[-1]
                                        if extremes else None)
                                    preferred_positions = [j for j, candidate in enumerate(candidates)
                                        if preferred_index is not None and
                                        int(candidate.get('index', -999999)) == int(preferred_index)]
                                    if preferred_positions:
                                        preferred_position = preferred_positions[0]
                                        scored.update(
                                            choice=preferred_position + 1,
                                            plan=candidates[preferred_position]['plan'],
                                            option=candidates[preferred_position]['index'])
                                        scored['selection'].update(
                                            contact_risk_pre_detection_extreme_preferred=True,
                                            contact_risk_pre_detection_extreme_index=int(preferred_index),
                                            contact_risk_pre_detection_extreme_distance=reserve_distance)
                                        forced_pre_detection_choice = True
                            scored['selection'].update(
                                contact_escape_candidates_added=[
                                    int(candidate['index'])
                                    for candidate in escape_candidates],
                                contact_escape_default_probability=base_probability.tolist(),
                                contact_escape_selection_recomputed=True)
                            if rejected_negative_probe:
                                scored['selection']['contact_escape_negative_probe_rejected'] = (
                                    rejected_negative_probe)
                            if valid_negative_probe_indices:
                                scored['selection']['contact_escape_negative_probe_valid'] = (
                                    valid_negative_probe_indices)
            if (((hybrid and advice_kind == 'observed_prefix_fast') or
                    pre_detection_escape_context) and
                    not forced_pre_detection_choice and
                    forced is None and
                    (not forced_prefix_fallback or pre_detection_escape_context) and
                    (contact_gate or scored.get('choice', 0) == 0)):
                # When the goal witness is unavailable, the learned head can
                # over-prefer the current controller even when it predicts an
                # almost-certain contact and almost no success.  Only then do
                # we permit a narrow counterfactual intervention.  The chosen
                # candidate must reduce contact, retain a meaningful success
                # probability, and have a low conservative-failure estimate;
                # geometric margin remains a hard filter, not the objective.
                probabilities = scored.get('selection', {}).get('outcome_probability', [])
                if probabilities and len(probabilities) == len(candidates) + 1:
                    current_probability = np.asarray(probabilities[0], dtype=float)
                    contact_gate = bool(getattr(public, 'contact_risk_gate', False) and
                                        (getattr(public.belief, 'detected_ever', False) or
                                         pre_gate_allowed))
                    conservative_crisis = bool(
                        contact_gate and
                        getattr(public, 'contact_risk_conservative_first', False) and
                        current_probability.shape[0] >= 4 and
                        current_probability[0] < CONTACT_CRISIS_SUCCESS_FLOOR and
                        current_probability[1] >= CONTACT_CRISIS_CONTACT_FLOOR)
                    eligible = []
                    if (current_probability.shape[0] >= 4 and
                        (pre_detection_static_crisis or (
                            current_probability[0] < (float(getattr(
                                public, 'contact_risk_success_limit', .20))
                                if contact_gate else .05) and
                            current_probability[1] >= (float(getattr(
                                public, 'contact_risk_contact_floor', .70))
                                if contact_gate else .50)))):
                        for j, raw in enumerate(probabilities[1:]):
                            probability = np.asarray(raw, dtype=float)
                            if probability.shape[0] < 4:
                                continue
                            contact_drop = current_probability[1] - probability[1]
                            conservative_limit = (float(getattr(
                                public, 'contact_risk_conservative_limit', .40))
                                if contact_gate else .05)
                            absolute_escape_ok = bool(
                                pre_detection_static_crisis and
                                probability[0] >= float(getattr(
                                    public, 'contact_risk_pre_detection_min_success', .25)) and
                                probability[1] <= float(getattr(
                                    public, 'contact_risk_contact_floor', .70)) and
                                probability[2] <= .20 and
                                probability[3] <= (float(getattr(
                                    public, 'contact_risk_pre_detection_conservative_limit', .40))
                                    if pre_detection_static_crisis else conservative_limit))
                            if ((contact_drop >= .10 or absolute_escape_ok) and
                                    (probability[0] >= .25 or absolute_escape_ok) and
                                    probability[2] <= .20 and
                                    (probability[3] <= conservative_limit or
                                     absolute_escape_ok)):
                                if contact_gate and not conservative_crisis:
                                    # Once the default is already predicted to be
                                    # contact-dominated, select the checked
                                    # counterfactual by contact probability first.
                                    # The previous ordering minimized conservative
                                    # failure first and could retain a candidate
                                    # with a large residual contact risk simply
                                    # because it was less likely to stop.
                                    order = (float(probability[1]),
                                        -float(probability[0]),
                                        float(probability[2]),
                                        float(probability[3]))
                                else:
                                    order = (float(probability[3]),
                                        -float(probability[0]),
                                        float(probability[1]),
                                        float(probability[2]))
                                eligible.append((*order, j, probability.tolist(),
                                    float(contact_drop)))
                    if (contact_gate and escape_candidate_positions and eligible):
                        if not any(item[4] in escape_candidate_positions
                                   for item in eligible):
                            eligible = []
                    if eligible:
                        ranked_eligible = eligible
                        if (contact_gate and getattr(
                                public, 'contact_risk_negative_probe_soft', False)
                                and negative_probe_positions):
                            robust = [item for item in eligible
                                if item[4] in negative_probe_positions]
                            if robust:
                                ranked_eligible = robust
                                scored['selection']['negative_probe_preferred'] = True
                        _, _, _, _, selected, selected_probability, contact_drop = min(
                            ranked_eligible)
                        escape_preferred = False
                        if contact_gate and escape_candidate_positions:
                            escape_eligible = [item[4] for item in eligible
                                if item[4] in escape_candidate_positions]
                            selected_contact = float(selected_probability[1])
                            if pre_detection_static_crisis:
                                near_best_escape = [j for j in escape_eligible
                                    if float(probabilities[j + 1][1]) <= float(
                                        getattr(public, 'contact_risk_contact_floor', .70))]
                            elif getattr(public, 'contact_risk_escape_relaxed', False):
                                # In a contact crisis, a checked side-bank escape
                                # may be preferable even when an ordinary
                                # candidate has a slightly lower predicted
                                # contact rate.  Keep the original admission
                                # thresholds above; relax only the tie to the
                                # ordinary candidate and require the same
                                # minimum contact reduction from the default.
                                near_best_escape = [j for j in escape_eligible
                                    if (float(probabilities[j + 1][1]) <=
                                        min(current_probability[1] - .10,
                                            CONTACT_ESCAPE_MAX_PREDICTED_CONTACT))]
                            else:
                                near_best_escape = [j for j in escape_eligible
                                    if float(probabilities[j + 1][1]) <= selected_contact + .02]
                            if near_best_escape:
                                selected = min(near_best_escape, key=lambda j: (
                                    float(probabilities[j + 1][1]),
                                    -float(probabilities[j + 1][0]),
                                    float(probabilities[j + 1][2]),
                                    float(probabilities[j + 1][3])))
                                selected_probability = np.asarray(
                                    probabilities[selected + 1], dtype=float).tolist()
                                contact_drop = float(current_probability[1] -
                                    selected_probability[1])
                                escape_preferred = True
                        if not (contact_gate and not escape_preferred and not conservative_crisis):
                            scored.update(choice=selected + 1,
                                plan=candidates[selected]['plan'],
                                option=candidates[selected]['index'])
                            scored['selection'].update(
                                risk_gated_short_fallback=True,
                                contact_risk_gate=contact_gate,
                                risk_gated_candidate=selected + 1,
                                risk_gated_contact_drop=contact_drop,
                                risk_gated_order=('conservative_first' if conservative_crisis
                                    else ('contact_first' if contact_gate
                                    else 'conservative_first')),
                                risk_gated_conservative_limit=(float(getattr(
                                    public, 'contact_risk_conservative_limit', .40))
                                    if contact_gate else .05),
                                risk_gated_default_success_limit=(float(getattr(
                                    public, 'contact_risk_success_limit', .20))
                                    if contact_gate else .05),
                                risk_gated_default_contact_floor=(float(getattr(
                                    public, 'contact_risk_contact_floor', .70))
                                    if contact_gate else .50),
                                risk_gated_pre_detection_static_crisis=(
                                    pre_detection_static_crisis),
                                risk_gated_escape_preferred=escape_preferred,
                                risk_gated_probability=selected_probability,
                                risk_gated_current_probability=current_probability.tolist())
                        else:
                            scored['selection']['contact_risk_sidebank_abstained'] = True
            # Re-apply the default-retention guard after any risk-gated
            # rescoring.  The escape branch can rebuild the candidate tensor;
            # doing this only before that rebuild would be silently undone.
            final_probabilities = scored.get('selection', {}).get(
                'outcome_probability', [])
            if (hybrid and advice_kind == 'observed_prefix_fast' and
                    request_learned and forced is None and
                    scored.get('choice', 0) != 0):
                if (final_probabilities and len(final_probabilities[0]) >= 1 and
                        float(final_probabilities[0][0]) >=
                        OBSERVED_DEFAULT_SUCCESS_FLOOR):
                    final_default_success = float(final_probabilities[0][0])
                    scored.update(choice=0, plan=None, option=-1)
                    scored['selection'].update(
                        observed_default_success_retained=True,
                        observed_default_success_floor=OBSERVED_DEFAULT_SUCCESS_FLOOR,
                        observed_default_success_probability=final_default_success,
                        pre_gate_choice=int(scored['selection'].get('selected', 0)))
                    scored['selection']['selected'] = 0
            if (advice_kind in ('observed_goal_program',
                                'observed_goal_program_stopping') and
                    forced is None and scored.get('choice', 0) != 0):
                goal_detail = bank.get('goal_program', {})
                dynamic_certificate = bool(goal_detail.get(
                    'dynamic_certificate', False))
                static_margin = float(goal_detail.get('static_margin', -np.inf))
                committed_input = np.asarray(goal_detail.get(
                    'actual_committed_input', [0., 0.]), dtype=float).ravel()
                goal_parameters = np.asarray(goal_detail.get(
                    'parameters', [np.inf, np.inf]), dtype=float).ravel()
                short_goal_program = bool(
                    goal_parameters.size >= 2 and
                    float(goal_parameters[1]) <= .80 + 1e-8)
                aggressive_goal_input = bool(
                    committed_input.size >= 2 and
                    (abs(float(committed_input[1])) >= .50 or
                     abs(float(committed_input[0])) >= 1.00))
                if (not dynamic_certificate and static_margin < .15 and
                        short_goal_program and aggressive_goal_input):
                    scored.update(choice=0, plan=None, option=-1)
                    scored['selection'].update(
                        goal_program_low_margin_abstained=True,
                        goal_program_static_margin=static_margin,
                        goal_program_aggressive_input=committed_input.tolist(),
                        goal_program_dynamic_certificate=False)
                    scored['selection']['selected'] = 0
            if (forced is not None and request_learned and
                    getattr(public, 'counterfactual_match_selection_work', False)):
                shadow = score_default(public,selector,state,candidates,default,None,'conditional_return')
                scored['selection']['shadow_policy_choice'] = shadow['choice']
                scored['selection']['policy_selection_work_preserved'] = True
            if (choice_rule == 'task_first' or hybrid) and forced is None and not request_learned:
                scored['selection'].update(factual_forced_choice=False,
                    choice_rule='checked_static_goal_program' if advice_kind.startswith('observed_goal_program')
                        else 'first_public_task_ranked_return', old_model_prediction_not_used=True)
            if hybrid:
                scored['advice_kind'] = advice_kind
                scored['selection'].update(goal_or_preserved_prefix=True,
                    preserved_prefix_fallback=advice_kind == 'observed_prefix_fast',
                    healthy_actual_default_retained=healthy_default)
                if forced_prefix_fallback:
                    scored['selection']['forced_after_goal_rejection'] = True
                if healthy_default:
                    scored['selection']['factual_forced_choice'] = False
            if (bank.get('anticipatory_yield', False) and forced is None):
                probabilities = scored.get('selection', {}).get('outcome_probability', [])
                if probabilities and len(probabilities) == len(candidates) + 1:
                    default_success = float(probabilities[0][0])
                    default_contact = (float(probabilities[0][1])
                                       if len(probabilities[0]) > 1 else 1.)
                    default_conservative = (float(probabilities[0][3])
                        if len(probabilities[0]) > 3 else 1.)
                    robust_risk = bool(default_contact >= .20 or
                                       default_conservative >= .40)
                    robust_gate = bool(getattr(
                        public, '_anticipatory_yield_robust_gate_once', False))
                    trigger = getattr(public, 'current_reserve_trigger', None)
                    robust_window = (isinstance(trigger, dict) and
                        int(trigger.get('braking_ticks', 999)) <= 7 and
                        float(trigger.get('reserve_distance', -np.inf)) >= 1.75 and
                        float(trigger.get('previous_prefix_end_dynamic_margin', -np.inf)) >= 2.80)
                    if (robust_gate and default_success >= .90 and
                            robust_window and robust_risk and candidates):
                        # A high default score can still be overconfident when
                        # the hidden dynamic actor changes the long-horizon
                        # outcome.  Prefer the first fully checked yield option
                        # only in this explicit robustness experiment; cases
                        # with uncertain default value keep the learned policy.
                        scored.update(choice=1,
                            plan=candidates[0]['plan'],
                            option=candidates[0]['index'])
                        scored['selection'].update(
                            anticipatory_yield_robust_override=True,
                            anticipatory_yield_robust_threshold=.90,
                            anticipatory_yield_robust_default_success=default_success,
                            anticipatory_yield_robust_window=dict(
                                braking_ticks=trigger.get('braking_ticks'),
                                reserve_distance=trigger.get('reserve_distance'),
                                previous_prefix_end_dynamic_margin=trigger.get(
                                    'previous_prefix_end_dynamic_margin')),
                            anticipatory_yield_robust_candidate=0)
                    elif (scored.get('choice', 0) != 0 and
                            default_success >= ANTICIPATORY_DEFAULT_SUCCESS_FLOOR):
                        scored.update(choice=0, plan=None, option=-1)
                        scored['selection'].update(
                            anticipatory_default_success_retained=True,
                            anticipatory_default_success_floor=ANTICIPATORY_DEFAULT_SUCCESS_FLOOR,
                            anticipatory_default_success_probability=default_success,
                            pre_gate_choice=int(scored['selection'].get('selected', 0)))
                        scored['selection']['selected'] = 0
                    elif (robust_gate and default_success >= .90 and
                            robust_window and not robust_risk):
                        scored['selection'].update(
                            anticipatory_robust_low_risk_default_retained=True,
                            anticipatory_robust_default_contact=default_contact,
                            anticipatory_robust_default_conservative=default_conservative)
            if pre_detection_dynamic_abstain and forced is None:
                scored.update(choice=0, plan=None, option=-1)
                scored['selection'].update(
                    pre_detection_dynamic_margin_abstained=True,
                    pre_detection_dynamic_margin=float(best_dynamic),
                    pre_detection_dynamic_margin_floor=-.05,
                    pre_detection_pre_gate_choice=int(
                        scored['selection'].get('selected', 0)))
                scored['selection']['selected'] = 0
            if forced is not None:
                assert 0 <= forced <= len(candidates)
                if advice_kind in ('conditional_return_fast','observed_prefix_fast',
                        'observed_goal_program','observed_goal_program_stopping'):
                    scored['selection'].update(selected=forced,forced_diagnostic_choice=True)
                    def geometric_plan(plan):
                        return None if plan is None else dict(tick=plan.tick,path=plan.path,
                            controls=plan.controls,source=plan.source,first=plan.first,
                            execution_horizon=getattr(plan,'execution_horizon',len(plan.controls)-1))
                    scored['geometric_training_input']=dict(source_tick=public.tick,
                        state=public.ego,current=public.scheduled['control'] if public.scheduled else public.current,
                        active_support=public.belief.active,received_observation=public.observe_cached,
                        default=geometric_plan(default['plan']),
                        candidates=[geometric_plan(c['plan']) for c in candidates],
                        reference=public.online_reference,goal=public.goal,
                        continuation_contract_version=float(getattr(public,'contract_version_override',2.)),
                        forced_choice=forced,hidden_truth_used=False)
                else:
                    from .precise_contract_context import occupancy_context
                    from .joint_contract_actor_critic import motion_context
                    if candidate_kind == 'prefix':
                        scored['selection']['shadow_choice'] = scored['choice']
                    scored.update(choice=forced, plan=None if not forced else candidates[forced - 1]['plan'],
                        option=-1 if not forced else candidates[forced - 1]['index'])
                    scored['selection'].update(selected=forced, forced_diagnostic_choice=True)
                    if prepared_input is None:
                        prepared_input = dict(source_points=occupancy_context(public), motion=motion_context(public))
                    scored['training_input'] = dict(state=scored['features'],
                        descriptors=np.asarray([c['descriptor'] for c in candidates]),
                        **prepared_input,
                        continuation_ready_first=float(getattr(public, 'contract_version_override', 2.)))
            scored.update(bank=bank, source_tick=public.tick, state=public.ego,
                current=public.scheduled['control'] if public.scheduled is not None else public.current,
                support=public.belief.active, bank_ms=1000 * (bank_done - began),
                worker_ms=1000 * (perf_counter() - began))
            if getattr(public, 'export_candidate_plans', False):
                scored['candidate_plans'] = [candidate['plan'] for candidate in candidates]
                scored['candidate_plans_source_tick'] = public.tick
                scored['training_input_compatible_with_actual_source'] = True
            connection.send_bytes(pickle.dumps(scored, protocol=5))
            public.__dict__.pop('_anticipatory_yield_robust_gate_once', None)
            public.__dict__.pop('_contact_risk_gate_once', None)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        connection.send(dict(error=traceback.format_exc()))
    finally:
        connection.close()


class Adviser:
    def __init__(self, env, model_root, pessimism=.5, threshold=.02):
        self.env = env
        self.revalidate_unchanged = (getattr(env, 'adviser_revalidate_unchanged', False) or
                                     getattr(env, 'adviser_rebuild_late_return', False))
        self.late_return_cache = None
        ctx = mp.get_context('spawn')
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=adviser_worker, args=(child,
            cloudpickle.dumps(public_context(env), protocol=5), model_root, pessimism, threshold,
            getattr(env, 'adviser_candidate_kind', 'prefix'), getattr(env, 'adviser_maximum_candidates', 6),
            getattr(env, 'adviser_choice_rule', 'learned'), getattr(env, 'return_speed_cap', None)))
        self.process.start()
        child.close()
        assert self.connection.poll(60), 'Adviser initialization timed out'
        ready = self.connection.recv()
        assert ready.get('ready'), ready
        self.outstanding, self.default_sent = False, False
        self.task_outstanding = False
        self.replay_source_tick = None

    def replay_mode(self):
        """Whether this adviser is running under an explicit numeric replay."""
        return bool(getattr(self.env, 'numeric_clock_replay', False))

    def replay_clock(self, tick=None):
        if not self.replay_mode():
            return None
        script = getattr(self.env, 'delay_script', None)
        ticks = None if script is None else script.get('ticks')
        if not ticks:
            return None
        if tick is None:
            tick = getattr(self.env, 'tick', 0)
        return ticks[int(tick) % len(ticks)]

    def start(self, env):
        previous_detail = {}
        if self.task_outstanding:
            if not self.connection.poll():
                return None
            task_result = pickle.loads(self.connection.recv_bytes())
            assert task_result.get('_task_repair_result'), task_result
            self.task_outstanding = False
            accept = getattr(self.env, '_accept_adviser_task_repair', None)
            if accept is not None:
                accept(task_result)
        if self.outstanding:
            if self.replay_mode():
                # Scripted replays must not let the OS scheduler decide
                # whether an already submitted result is visible at this
                # tick.  Wait for the child result, then apply the synthetic
                # arrival gate in the caller.
                previous = self.connection.recv()
            elif not self.connection.poll():
                return None
            else:
                previous = self.connection.recv()
            assert 'error' not in previous, previous
            previous_detail = {f'previous_result_{k}': previous[k] for k in ('bank_ms', 'worker_ms') if k in previous}
            self.outstanding = False
            if self.revalidate_unchanged and previous.get('plan') is not None:
                finish_ms = max(self.source_observe_ms + previous['worker_ms'],
                    self.default_event_ms + previous['worker_ms'] - previous['bank_ms'])
                previous['causal_ready_s'] = previous['source_tick'] * env.cfg['dt'] + finish_ms / 1000
                self.late_return_cache = previous
        if self.revalidate_unchanged and self.late_return_cache is not None:
            cached = self.late_return_cache
            now = env.tick * env.cfg['dt'] + env.observe_ms / 1000
            if now < cached['causal_ready_s']:
                return None
            reconstruct=getattr(env,'adviser_rebuild_late_return',False)
            return dict(previous_detail, packet_bytes=0, packet_ms=0.,
                late_unchanged_queue_revalidation=not reconstruct,
                late_return_reconstruction=reconstruct,prior_source_tick=cached['source_tick'],
                prior_result_ready_s=cached['causal_ready_s'])
        began = perf_counter()
        source_packet=getattr(env,'_post_adviser_source_packet',None)
        packet = dynamic_packet(env) if source_packet is None else source_packet
        env._post_adviser_source_packet=None
        if getattr(env,'adviser_start_after_default',False) and source_packet is None:
            # The executor has consumed the old scheduled input into current.
            # Its newly scheduled default is still an optional next input.
            packet['fields']['scheduled']=None
        packet.update(horizon=getattr(env, 'adviser_horizon', 10),
            forced_choice=getattr(env, 'adviser_forced_choice', None))
        payload = pickle.dumps(packet, protocol=5)
        self.connection.send_bytes(payload)
        self.replay_source_tick = int(env.tick)
        self.source_observe_ms = env.observe_ms
        self.default_event_ms = env.observe_ms
        self.outstanding, self.default_sent = True, False
        packet_ms = 1000 * (perf_counter() - began)
        clock = self.replay_clock(self.replay_source_tick)
        if clock is not None and 'adviser_packet_ms' in clock:
            packet_ms = float(clock['adviser_packet_ms'])
        return dict(packet_bytes=len(payload), packet_ms=packet_ms,
            original_queue_context_retained=source_packet is not None,**previous_detail)

    def submit_task_repair(self, packet):
        """Submit a public static-path job only while the adviser is idle."""
        if self.outstanding or self.task_outstanding or not self.process.is_alive():
            return False
        payload = dict(packet, _task_repair_request=True)
        self.connection.send_bytes(pickle.dumps(payload, protocol=5))
        self.task_outstanding = True
        return True

    def poll_task_repair(self):
        if not self.task_outstanding or not self.connection.poll():
            return False
        result = pickle.loads(self.connection.recv_bytes())
        assert result.get('_task_repair_result'), result
        self.task_outstanding = False
        accept = getattr(self.env, '_accept_adviser_task_repair', None)
        if accept is not None:
            accept(result)
        return True

    def finish(self, default, wait_s):
        self.submit_default(default)
        return self.receive(wait_s)

    def submit_default(self, default, event_ms=None):
        assert not self.default_sent
        if event_ms is not None:
            self.default_event_ms = float(event_ms)
        self.connection.send_bytes(pickle.dumps(default, protocol=5))
        self.default_sent = True

    def receive(self, wait_s):
        if self.replay_mode():
            # The worker result is still computed by the real CPU child, but
            # the parent no longer uses wall-clock availability as a hidden
            # branch condition.  This keeps candidate generation real while
            # making the replay's service timing explicit and repeatable.
            result = pickle.loads(self.connection.recv_bytes())
            self.outstanding = False
            clock = self.replay_clock(self.replay_source_tick)
            if clock is not None and isinstance(result, dict) and not result.get('cancelled'):
                if 'adviser_bank_ms' in clock:
                    result['bank_ms'] = float(clock['adviser_bank_ms'])
                if 'adviser_worker_ms' in clock:
                    result['worker_ms'] = float(clock['adviser_worker_ms'])
                result['replay_source_tick'] = self.replay_source_tick
            return result
        if wait_s <= 0.:
            return None
        if not self.connection.poll(max(0., wait_s)):
            return None
        self.outstanding = False
        result = pickle.loads(self.connection.recv_bytes())
        assert 'error' not in result, result
        return result

    def cancel(self):
        if self.outstanding and not self.default_sent:
            self.connection.send_bytes(pickle.dumps(None, protocol=5))
            self.default_sent = True

    def close(self):
        self.cancel()
        if self.process.is_alive():
            self.connection.send_bytes(b'close')
            self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        self.connection.close()
        assert not self.process.is_alive()


class ParallelAdviserEnv(ExecutionDefaultProactiveEnv):
    adviser_cutoff_ms = 60.

    def configure_adviser(self, model_root, matched_current=False, cutoff_ms=60.):
        self.adviser = Adviser(self, model_root)
        self.adviser_matched_current = matched_current
        self.adviser_cutoff_ms = float(cutoff_ms)
        self.adviser_attempts = 0
        self.adviser_suppressed = False
        self.adviser_active = False

    def early_opportunity(self):
        if getattr(self, 'adviser_suppressed', False):
            return False
        return super().early_opportunity()

    @contextmanager
    def mobile_hooks(self):
        from .portable_flow import execution_modules
        from .path_braking_recourse import PrefixPlan
        with super().mobile_hooks():
            originals = [(module, module.feedback) for module in execution_modules()]

            def wrap(original):
                def feedback(safety, state, current, belief):
                    default = original(safety, state, current, belief)
                    if getattr(self, '_post_adviser_active', False):
                        self._post_adviser_feedback = default
                        return default
                    if not self.adviser_active or self.adviser.default_sent:
                        return default
                    # Training describes an undetected track proposal. Do not
                    # substitute a ready planner or another fallback contract.
                    scope = default.get('scope', '')
                    if (scope not in ('online_checked_moving_prefix', 'online_stopped_prefix')
                            and not getattr(self, 'adviser_allow_all_defaults', False)):
                        self.adviser.cancel()
                        self.adviser_detail['reason'] = 'different_default_controller'
                        return default
                    plan = PrefixPlan(self.tick, np.r_[np.asarray(state)[None], default['path']],
                        np.r_[np.asarray(current)[None], default['controls']], 'actual_default_feedback', 'default')
                    # QueueEnv temporarily adds measured prework to observe_ms.
                    # The independent adviser clock already spans that work.
                    replay_clock = self.adviser.replay_clock(self.adviser.replay_source_tick)
                    if (replay_clock is not None and
                            'adviser_default_ready_ms' in replay_clock):
                        spent = float(replay_clock['adviser_default_ready_ms'])
                    else:
                        spent = self.adviser_observation_ms + 1000 * (perf_counter() - self.adviser_begin)
                    result = self.adviser.finish(dict(plan=plan), (self.adviser_cutoff_ms - spent) / 1000)
                    if (replay_clock is not None and
                            'adviser_result_arrival_ms' in replay_clock):
                        arrival = float(replay_clock['adviser_result_arrival_ms'])
                    else:
                        arrival = self.adviser_observation_ms + 1000 * (perf_counter() - self.adviser_begin)
                    if arrival > self.adviser_cutoff_ms:
                        result = None
                    self.adviser_detail.update(default_scope=scope, default_ready_ms=spent,
                        result_received=result is not None, result_arrival_ms=arrival,
                        remaining_dispatch_checks=True)
                    if result is None:
                        self.adviser_detail['reason'] = 'adviser_cutoff'
                        return default
                    error = np.asarray(state) - result['state']
                    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
                    compatible = (result['source_tick'] == self.tick and abs(error).max() < 1e-8
                        and abs(current - result['current']).max() < 1e-8
                        and np.array_equal(belief.active, result['support']))
                    self.adviser_detail.update(queue_compatible=compatible, bank_ms=result['bank_ms'],
                        worker_ms=result['worker_ms'], proposed_choice=result['choice'])
                    if not compatible:
                        self.adviser_detail['reason'] = 'source_queue_changed'
                        return default
                    if 'training_input' in result:
                        self.adviser_training_input = result['training_input']
                        self.adviser_requested_controls = None if result['plan'] is None else result['plan'].controls.copy()
                    choice = 0 if self.adviser_matched_current else result['choice']
                    horizon = getattr(self, 'adviser_horizon', 10)
                    event = dict(tick=self.tick, choice=choice, mode='current' if not choice else 'maneuver_then_current',
                        option=result['option'] if choice else -1, bank=result['bank'],
                        selection=result['selection'], decision_phase='early', parallel_adviser=True,
                        hold_intervals=horizon if choice else 0, hidden_truth_used=False)
                    self.adviser_event = event
                    self.early_contract_used = True
                    if not choice:
                        self.adviser_detail['reason'] = 'current_controller_selected'
                        return default
                    proposed = result['plan']
                    check, path, inputs = proposed.verify(safety, state, current, belief)
                    self.adviser_detail['recheck'] = check
                    if not check['valid']:
                        self.adviser_detail['reason'] = 'independent_recheck_rejected'
                        return default
                    event['independent_recheck_passed'] = True
                    self.set_prefix(proposed, horizon)
                    self.contract_until = self.tick + horizon
                    self.online_next = max(self.online_next, self.contract_until)
                    self.rolling_detected = False
                    self.prefix_active = True
                    self.prefix_detail.update(requested=True, check=check,
                        start_tick=self.prefix_start, until_tick=self.prefix_until)
                    ready = getattr(self, 'ready_planner_detail', {})
                    if ready.get('backup_generation_skipped'):
                        ready['replaced_by_verified_adviser'] = True
                    self.adviser_detail['reason'] = 'checked_proposal_returned_to_executor'
                    return dict(default, control=inputs[1].copy(), path=path[1:].copy(),
                        controls=inputs[1:].copy(), finite=False, immediate_valid=True,
                        static=check['static'], full=check['full'], immediate=check['immediate'],
                        scope='online_checked_moving_prefix')
                return feedback

            for module, original in originals:
                module.feedback = wrap(original)
            try:
                yield
            finally:
                for module, original in originals:
                    module.feedback = original

    def decide(self, observation):
        if getattr(self, 'adviser_post_dispatch', False):
            from .post_default_adviser import decide_after_default
            return decide_after_default(self, observation)
        eligible = (self.early_opportunity() and self.adviser_attempts < getattr(self, 'adviser_attempt_limit', 3)
            and not (self.contract_until is not None and self.tick < self.contract_until))
        self.adviser_active, self.adviser_event = False, None
        self.adviser_detail = dict(attempted=False, actual_parallel_cpu_process=True,
            cutoff_ms=self.adviser_cutoff_ms, dispatch_budget_ms=(self.cfg['dt'] - self.cfg['sub_dt']) * 1000,
            actual_wall_clock_servo=False, hidden_truth_used=False)
        self.adviser_begin = perf_counter()
        sensor_ms = self.observe_ms
        self.adviser_observation_ms = sensor_ms
        before = {k: getattr(self, k, None) for k in
            ('prefix_plan', 'prefix_start', 'prefix_until', 'rolling_detected', 'online_next', 'contract_until')}
        if eligible:
            message = self.adviser.start(self)
            if message is not None:
                self.adviser_attempts += 1
                self.adviser_active = True
                self.adviser_detail.update(message, attempted=True, attempt=self.adviser_attempts)
        if self.adviser.replay_mode():
            # Packet serialization is part of the scripted service profile;
            # do not add the actual child-process wait to the synthetic clock.
            self.observe_ms += float(self.adviser_detail.get('packet_ms', 0.0))
        else:
            self.observe_ms += 1000 * (perf_counter() - self.adviser_begin)
        self.adviser_suppressed = True
        try:
            control, timing = super().decide(observation)
        finally:
            self.observe_ms = sensor_ms
            self.adviser_suppressed = False
            self.adviser.cancel()
        event = self.adviser_event
        if event is not None:
            admitted = bool(event['choice'] and event.get('independent_recheck_passed', False)
                and not timing['executor_deadline_miss']
                and timing['continuation_scope'] == 'online_checked_moving_prefix'
                and abs(np.asarray(timing['scheduled_action']) - self.prefix_plan.controls[1]).max() < 1e-8)
            event['execution_admission'] = dict(first_command_scheduled=admitted,
                deadline_miss=timing['executor_deadline_miss'], no_verifier_bypass=True)
            if event['choice'] and not admitted:
                for name, value in before.items():
                    setattr(self, name, value)
                self.early_contract_used = False
            self.contract_events.append(event)
            timing['critical_contract'] = event
        timing['parallel_adviser'] = self.adviser_detail
        return control, timing

    def close(self):
        if getattr(self, 'adviser', None) is not None:
            self.adviser.close()
            self.adviser = None
        return super().close()
