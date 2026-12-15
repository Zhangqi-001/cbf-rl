"""Queue-rooted moving tubes for a detected obstacle and truthful scope logging."""
from contextlib import contextmanager
from time import perf_counter
import numpy as np

from .continuous_prefix_data import ContinuousPrefixEnv
from .path_braking_recourse import PrefixPlan, track as stopped_or_short
from .portable_flow import execution_modules
from .task_recourse import FrozenController
from .common import read
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction
from src.stage2.safety import SCALE


class RecourseEnv(ContinuousPrefixEnv):
    def decide(self,observation):
        self._execution_outer_begin=perf_counter()
        old_nominal,old_intent=self.nominal.copy(),self.safety.last_intent.copy()
        self._static_handoff_root_matched=False
        prefix_priority=False;old_search=None
        if getattr(self,'prioritize_prefix',False):
            current=self.current
            if self.scheduled is not None:
                error=self.ego-self.scheduled['predicted_state']
                error[2]=(error[2]+np.pi)%(2*np.pi)-np.pi
                if abs(error).max()<=self.cfg['stage3e_state_tolerance']:
                    current=self.scheduled['control']
            self.safety.prepare(self.belief,self.map)
            if self.prefix_plan is not None and self.tick<self.prefix_until:
                check,_,_=self.prefix_plan.verify(self.safety,self.ego,current,self.belief)
                prefix_priority=bool(check['valid'])
            waiting=getattr(self,'s_continuation_wait',None)
            if waiting is not None and self.tick==waiting['tick']:
                error=self.ego-waiting['state'];error[2]=(error[2]+np.pi)%(2*np.pi)-np.pi
                self._static_handoff_root_matched=bool(abs(error).max()<=self.cfg['stage3e_state_tolerance'] and abs(current-waiting['current']).max()<1e-8)
                if self._static_handoff_root_matched:
                    self.online_reference=waiting['reference']
            if prefix_priority or self._static_handoff_root_matched:
                old_search=self.task_goal_next_search
                self.task_goal_next_search=max(old_search,self.tick+1)
        try:
            control,timing=super().decide(observation)
        finally:
            if old_search is not None:self.task_goal_next_search=old_search
        timing['contract_execution_priority']=dict(checked_prefix=prefix_priority,
            matching_static_handoff=self._static_handoff_root_matched)
        if timing.get('measured_event_service_includes_prework'):
            total=self.observe_ms+1000*(perf_counter()-self._execution_outer_begin)
            service=max(0.,total-timing['planner_roundtrip_ms'])
            old=timing['executor_ms'];charged=max(old,service)
            if charged>(self.cfg['dt']-self.cfg['sub_dt'])*1000 and not timing['executor_deadline_miss']:
                self.scheduled.update(control=self.current.copy(),scope='recourse_outer_deadline_hold',
                    observation_tick=self.current_observation_tick,meta=self.current_meta)
                timing.update(planner_accepted=False,feedback_takeover=False,executor_deadline_miss=True,
                    continuation_scope='recourse_outer_deadline_hold',selected_finite=False,
                    selected_immediate=False,selected_margins=dict(static=-100.,full=-100.,immediate=-100.))
                timing.get('continuous_prefix',{})['used']=False
                for name in ['mobile_admission','flow_commitment']:
                    if name in timing:timing[name]['dispatched']=False
                if 'task_goal_eligibility' in timing:
                    timing['task_goal_eligibility']['mobile_dispatched']=False
                self.nominal,self.safety.last_intent=old_nominal,old_intent
                self.safety.previous_intervention=float(np.linalg.norm((self.current-self.nominal)/SCALE))
                self.last_status=dict(backup_used=True,backup_failure=True)
            delta=max(0.,charged-old)/1000
            if timing['planner_launched'] and self.pending is not None and self.pending['observation_tick']==self.tick:
                self.pending['ready_s']+=delta;self.planner_busy_until+=delta
                timing['planner_start_s']+=delta;timing['planner_end_s']+=delta
            timing.update(executor_ms=charged,executor_done_s=self.tick*self.cfg['dt']+charged/1000,
                executor_outer_service_ms=service,complete_chain_ms=charged+timing['planner_roundtrip_ms'],
                measured_complete_chain_wall_ms=total,scheduled_action=self.scheduled['control'].tolist())
        return control,timing

    def set_prefix(self, plan, intervals):
        # A moving tube retains its actual checked remainder between proposals.
        count = len(plan.controls) - 1 if plan.source == 'moving_recourse' else intervals
        super().set_prefix(plan, min(count, len(plan.controls) - 1))

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            originals = [(module, module.feedback) for module in execution_modules()]

            def wrap(original):
                def feedback(safety, state, current, belief):
                    result = original(safety, state, current, belief)
                    check = self.prefix_detail.get('check', {})
                    if self.prefix_active and not check.get('strict_rest', False):
                        result = dict(result, finite=False, scope='checked_moving_prefix')
                    return result
                return feedback

            for module, function in originals:
                module.feedback = wrap(function)
            try:
                yield
            finally:
                for module, function in originals:
                    module.feedback = function


def build(cfg, case, profile, model, environment=RecourseEnv):
    controller = FrozenController(model)
    env = environment(read(cfg['base_config']), 'frozen_sac', controller,
        script=read(cfg['clocks'][profile]))
    controller.env = env
    env.configure_mobile('mobile_stopped14', cfg['parameters'], cfg['mobile_settings'])
    env.configure_commitment('information_handoff')
    options = dict(case_seed=case['seed'])
    if 'dynamic_seed' in case:
        options['dynamic_seed'] = case['dynamic_seed']
    env.reset(options=options)
    env.safety.prepare(env.belief, env.map)
    env.safety.initialize_lookout(env.belief, env.ego)
    return env


def propose(view, reference, horizon=25, guide=None, continuation=False,
            continuation_fast=False, allow_unconnected=False, time_budget_s=None,
            shooting=False):
    """Evaluate current-belief tubes with independent turning and acceleration."""
    began = perf_counter()
    cfg = view.cfg
    reference = np.asarray(reference)
    assert not any(hasattr(view, name) for name in ['target', 'hidden_exists', 'script', 'truth_rng'])
    # Each turn family is kept as a candidate, without mixing opposite turns.
    families = [(speed, curvature, hold) for speed in [.5, 1., 1.5, 2.]
        for curvature in np.linspace(-cfg['kmax'], cfg['kmax'], 9) for hold in [10, 20]]
    if guide is not None:
        families.extend((speed, 0., 0) for speed in [.5, 1., 1.5, 2.])
    families = np.asarray(families)
    speeds, curvatures, holds = families.T
    count = len(families)
    states = np.empty((horizon + 2, count, 4))
    controls = np.empty((horizon + 1, count, 2))
    states[0] = view.ego
    controls[0] = view.current
    states[1] = move_batch(states[0], controls[0], cfg['dt'], cfg['vmax'])
    rates = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    for tick in range(1, horizon + 1):
        distance = np.linalg.norm(states[tick, :, None, :2] - reference[None, :, :2], axis=-1)
        nearest = distance.argmin(-1)
        lookahead = np.minimum(arc[nearest] + 1.2, arc[-1])
        aim = np.c_[np.interp(lookahead, arc, reference[:, 0]),
            np.interp(lookahead, arc, reference[:, 1])]
        vector = aim - states[tick, :, :2]
        angle = np.arctan2(vector[:, 1], vector[:, 0]) - states[tick, :, 2]
        pursuit = 2. * np.sin(angle) / np.maximum(np.linalg.norm(vector, axis=1), .3)
        curvature = np.where(tick <= holds, curvatures, pursuit)
        desired = np.c_[1.8 * (speeds - states[tick, :, 3]), curvature]
        lower = np.maximum([cfg['amin'], -cfg['kmax']], controls[tick - 1] - rates)
        upper = np.minimum([cfg['amax'], cfg['kmax']], controls[tick - 1] + rates)
        controls[tick] = np.clip(desired, lower, upper)
        states[tick + 1] = move_batch(states[tick], controls[tick], cfg['dt'], cfg['vmax'])
    original_count = count
    shooting_parameters = None
    if shooting:
        from .moving_shooting import bank
        extra_states, extra_controls, shooting_parameters = bank(view,horizon)
        states = np.concatenate([states,extra_states],axis=1)
        controls = np.concatenate([controls,extra_controls],axis=1)
        count = states.shape[1]
    view.safety.prepare(view.belief, view.map)
    margins = view.safety.adjusted(states, view.tick)
    valid = np.isfinite(margins).all(axis=(0, 2)) & (margins.min(axis=(0, 2)) >= -1e-6)
    choices = np.flatnonzero(valid)
    result = None
    selected = None
    continuation_checks = []
    unconnected_escape = False
    if len(choices):
        endpoint = states[-1, :, :2]
        distance = np.linalg.norm(endpoint[:, None] - reference[None, :, :2], axis=-1)
        closest = distance.argmin(-1)
        task = arc[-1] - arc[closest] + distance.min(-1)
        if guide is not None:
            directed = guide.query(states[-1])
            fallback = guide.unreachable_penalty + np.linalg.norm(endpoint - guide.goal, axis=1)
            task = np.where(np.isfinite(directed), directed, fallback)
        ranked = choices[np.argsort(task[choices], kind='stable')]
        index = int(ranked[0])
        if continuation:
            from .nonholonomic_task_path import plan as static_plan
            index = None
            limit = 2 if continuation_fast else 3
            per_check = .010 if continuation_fast else .020
            max_nodes = 700 if continuation_fast else 1200
            total_budget = .025 if continuation_fast else .060
            if time_budget_s is not None:
                total_budget = min(total_budget, time_budget_s)
            for candidate in ranked[:limit]:
                if perf_counter() - began >= total_budget:
                    break
                _, _, check = static_plan(view.map, states[-1, candidate],
                    view.safety.goal, cfg, guide,
                    settings=dict(time_limit_s=min(per_check,
                        total_budget - (perf_counter() - began)), maximum_nodes=max_nodes),
                    initial_control=controls[-1, candidate])
                continuation_checks.append(dict(candidate=int(candidate), **check))
                if check['found']:
                    index = int(candidate)
                    break
            if index is None and allow_unconnected:
                index = int(ranked[0])
                unconnected_escape = True
        if index is None:
            choices = []
    if len(choices):
        exact = prediction(view.ego, controls[:, index], cfg)
        assert float(abs(exact - states[:, index]).max()) < 1e-8
        if index < original_count:
            maneuver = dict(speed=float(speeds[index]),curvature=float(curvatures[index]),
                hold=int(holds[index]),generation='turn_then_pursuit')
        else:
            speed, first, second = shooting_parameters[index-original_count]
            maneuver = dict(speed=float(speed),first_curvature=float(first),
                second_curvature=float(second),generation='two_turn_shooting')
        selected = dict(**maneuver, static=float(margins[:, index, 0].min()),
            dynamic=float(margins[:, index, 1].min()), task=float(task[index]))
        result = PrefixPlan(view.tick, exact, controls[:, index], 'moving_recourse', str(selected))
        check, _, _ = result.verify(view.safety, view.ego, view.current, view.belief)
        assert check['valid']
    return result, dict(candidates=count, valid=int(valid.sum()), selected=selected,
        horizon=horizon, compute_ms=1000 * (perf_counter() - began),
        continuation_checks=continuation_checks,
        unconnected_escape=unconnected_escape,
        static_valid=int((margins[:, :, 0].min(0) >= -1e-6).sum()),
        dynamic_valid=int((margins[:, :, 1].min(0) >= -1e-6).sum()),
        scope='current_belief_moving_tube', strict_rest_required=False,
        persistent_certified=False, hidden_truth_used=False)


def track(view, reference, mode='moving', guide=None, native_rollout=False, budget_ms=None,
          repair_allowed=True, repair_reference=None):
    began = perf_counter()
    shooting = mode == 'cautious_shooting'
    if shooting:
        mode = 'cautious_escape'
    repair = None
    repair_reused = repair_reference is not None
    if repair_reused:
        reference = np.asarray(repair_reference)
    fast = mode == 'continuation_fast'
    risk_modes = ['cautious', 'escape', 'cautious_escape']
    repair_early = mode in ['continuation_repair', 'continuation_all'] + risk_modes
    if (not repair_reused and repair_allowed and mode in
            ['reroute', 'continuation', 'continuation_fast', 'continuation_repair', 'continuation_all'] + risk_modes
            and (view.belief.detected_ever or repair_early)):
        from .nonholonomic_task_path import plan as static_plan
        assert guide is not None
        repaired, _, repair = static_plan(view.map, view.ego, view.safety.goal,
            view.cfg, guide, settings=dict(time_limit_s=.020 if budget_ms is not None else .035,
                maximum_nodes=1500),
            initial_control=view.current)
        if repaired is not None:
            reference = repaired
    plan, detail = stopped_or_short(view, reference,
        selection_mode='prefix_dynamic_after_detection', allow_prefix=True,
        min_prefix_end_margin=.15, allow_emergency=False, native_rollout=native_rollout,
        undetected_prefix_speed=1.0 if mode in ['cautious', 'cautious_escape'] else None)
    detail['moving_recourse'] = None
    detail['task_repair'] = repair
    detail['task_repair_adviser_used'] = repair_reused
    if mode in ['moving', 'guided', 'reroute', 'continuation', 'continuation_fast', 'continuation_repair', 'continuation_all'] + risk_modes and (view.belief.detected_ever or mode == 'continuation_all') and (plan is None or detail['selected_short_prefix']):
        moving, moving_detail = propose(view, reference, guide=guide,
            continuation=mode in ['continuation', 'continuation_fast', 'continuation_repair', 'continuation_all'] + risk_modes,
            continuation_fast=fast, allow_unconnected=mode in ['escape', 'cautious_escape'],
            time_budget_s=None if budget_ms is None else
                max(0., budget_ms/1000 - (perf_counter() - began)), shooting=shooting)
        detail['moving_recourse'] = moving_detail
        if moving is not None:
            plan = moving
            detail['selected_short_prefix'] = True
            detail['selected'] = moving_detail['selected']
    return plan, detail
