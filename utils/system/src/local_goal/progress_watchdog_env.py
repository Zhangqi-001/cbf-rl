"""Opt-in progress watchdog wrapper with an unchanged default execution path.

The regular contract environments remain byte-for-byte on the historical
implementation.  This module is selected only for a watchdog experiment and
adds one bounded progress query after a real contract has stalled.
"""

from contextlib import contextmanager
from types import MethodType
from time import perf_counter

import numpy as np

from .parallel_contract_adviser import Adviser
from .joint_observed_reserve import JointObservedReserveEnv
from . import reserve_contract_adviser as reserve_module
from .progress_watchdog import (
    enable_chain as progress_watchdog_enable_chain,
    state as progress_watchdog_state,
    trigger as progress_watchdog_trigger,
    viability_trigger,
)


def _fallback_progress_gate(env):
    """Permit goal-progress reranking only when the default is not already
    a finite continuation and the ego heading is aligned with the public goal.

    A short path can look attractive while pointing into a hidden crossing
    when the vehicle is still turning.  The gate keeps the historical
    fallback in that regime; an explicit stagnation watchdog trigger may
    override the gate because it has already established a causal progress
    regression.
    """
    if not getattr(env, 'goal_program_force_prefix_fallback', False):
        return True, None
    delta = np.asarray(env.goal[:2], dtype=float) - np.asarray(env.ego[:2], dtype=float)
    goal_heading = float(np.arctan2(delta[1], delta[0]))
    error = float((goal_heading - float(env.ego[2]) + np.pi) % (2 * np.pi) - np.pi)
    scope = (getattr(env, 'last_timing', None) or {}).get('continuation_scope')
    allowed = abs(error) <= 0.20 and scope not in (
        'planner_finite', 'planner_prefix_only')
    return allowed, dict(heading_error=error, default_scope=scope)


def _cached_progress_task_repair(env):
    """Reuse the remaining public-map route after a repair is admitted.

    The route suffix is only a proposal cache.  Every newly exposed prefix is
    rebuilt at the current tick and rechecked against the current belief and
    queue, so a changed occupancy support simply invalidates the cache and
    falls back to a fresh static search.
    """
    cached = getattr(env, '_progress_task_repair_route', None)
    if not cached:
        return None
    try:
        from .path_braking_recourse import PrefixPlan

        base_tick = int(cached['tick'])
        route_path = np.asarray(cached['path'], dtype=float)
        route_controls = np.asarray(cached['controls'], dtype=float)
        index = int(env.tick) - base_tick
        if index < 0 or index + 5 >= len(route_controls):
            return None
        current = np.asarray(env.current, dtype=float).copy()
        env.safety.prepare(env.belief, env.map)
        goal = np.asarray(env.goal[:2], dtype=float)
        origin = float(np.linalg.norm(np.asarray(env.ego[:2]) - goal))
        remaining = route_path[index:]
        future_progress = float(origin - np.linalg.norm(
            remaining[:, :2] - goal, axis=1).min())
        attempts = []
        for horizon in (15, 10, 5, 20):
            if horizon > len(route_controls) - index:
                continue
            prefix = PrefixPlan(
                int(env.tick), route_path[index:index + horizon + 1],
                route_controls[index:index + horizon],
                'progress_task_repair_cached',
                f'cached_task_repair_h{horizon}')
            check, _, _ = prefix.verify(
                env.safety, env.ego, current, env.belief)
            progress = float(origin - np.linalg.norm(
                np.asarray(prefix.path)[:, :2] - goal, axis=1).min())
            attempts.append(dict(horizon=horizon, valid=bool(check.get('valid', False)),
                                 progress=progress, future_progress=future_progress,
                                 static=check.get('static'), full=check.get('full'),
                                 immediate=check.get('immediate'), reason=check.get('reason')))
            future_turn = bool(
                horizon >= 10 and future_progress >= .5 and
                cached.get('static_margin', -np.inf) >= 0.)
            if check.get('valid', False) and (progress >= .05 or future_turn):
                prefix.execution_horizon = horizon
                prefix._progress_watchdog_route_path = route_path
                prefix._progress_watchdog_route_controls = route_controls
                prefix._progress_watchdog_route_tick = base_tick
                return dict(
                    found=True, source='cached_route', horizon=horizon,
                    goal_progress=progress,
                    selection_progress=max(progress, future_progress),
                    future_goal_progress=future_progress,
                    future_turn=future_turn, check=check,
                    prefix_attempts=attempts, hidden_truth_used=False,
                    dynamic_certificate=False, plan=prefix)
        return dict(found=True, source='cached_route',
                    reason='no_checked_cached_prefix_with_progress',
                    prefix_attempts=attempts, hidden_truth_used=False,
                    dynamic_certificate=False, plan=None)
    except Exception as exc:
        return dict(found=False, source='cached_route',
                    reason='cached_route_exception', error=repr(exc),
                    hidden_truth_used=False, dynamic_certificate=False, plan=None)


def _remember_progress_task_route(env, plan):
    """Keep only public static-route arrays for a future rechecked suffix."""
    path = getattr(plan, '_progress_watchdog_route_path', None)
    controls = getattr(plan, '_progress_watchdog_route_controls', None)
    if path is None or controls is None:
        return
    env._progress_task_repair_route = dict(
        tick=int(getattr(plan, '_progress_watchdog_route_tick', env.tick)),
        path=np.asarray(path, dtype=float).copy(),
        controls=np.asarray(controls, dtype=float).copy(),
        static_margin=float(getattr(plan, '_progress_watchdog_static_margin', 0.)),
    )


def _build_progress_task_repair(env):
    """Build one public-map task path and retain only a checked prefix.

    The ordinary observed-prefix bank can contain only short continuation
    maneuvers.  When all of them have zero public goal progress, an explicit
    watchdog may request a bounded known-static task search.  Its prefix is
    still verified against the current belief and queue before admission; the
    static search is never treated as a dynamic safety certificate.
    """
    try:
        from .nonholonomic_task_path import plan as static_plan
        from .path_braking_recourse import PrefixPlan

        cached = _cached_progress_task_repair(env)
        if cached is not None:
            if cached.get('plan') is not None:
                _remember_progress_task_route(env, cached['plan'])
                return cached

        current = (env.current if getattr(env, '_progress_watchdog_parent_repair', False)
                   else env.scheduled['control'] if env.scheduled is not None
                   else env.current).copy()
        chain_retry = bool(
            getattr(env, '_progress_watchdog_task_repair_chain', False) and
            int(getattr(env, '_progress_watchdog_state', {}).get('uses', 0)) > 0)
        # The first rescue gets the full bounded search.  Later chain retries
        # already have a valid route family and must leave enough of the
        # parent-side 75 ms cutoff for queue compatibility and final safety
        # admission; the smaller search is still ample for the observed
        # d0p10 turn (the previous search expanded fewer than 30 nodes).
        search_settings = (dict(time_limit_s=.010, maximum_nodes=600)
                           if chain_retry else
                           dict(time_limit_s=.020, maximum_nodes=1200))
        path, controls, detail = static_plan(
            env.map, env.ego, env.goal, env.cfg, env.online_guide,
            settings=search_settings,
            initial_control=current)
        summary = dict(found=path is not None, search=detail,
                       hidden_truth_used=False, dynamic_certificate=False)
        if path is None or controls is None:
            return summary
        env.safety.prepare(env.belief, env.map)
        goal = np.asarray(env.goal[:2], dtype=float)
        origin = float(np.linalg.norm(np.asarray(env.ego[:2]) - goal))
        current_goal_heading = float(np.arctan2(
            goal[1] - env.ego[1], goal[0] - env.ego[0]))
        current_heading_error = float(abs((current_goal_heading - env.ego[2] +
            np.pi) % (2 * np.pi) - np.pi))
        future_progress = float(origin - detail.get('goal_distance', origin))
        attempts = []
        # The task-repair contract is deliberately short and must share the
        # parent-side post-default deadline.  Long prefixes are frequently
        # rejected by the updated belief support before a shorter prefix is
        # checked; testing them first wastes the remaining dispatch budget.
        # Prefer the shortest practical turn first, while retaining the
        # longer horizons as a fallback for layouts that need them.
        horizons = ((15, 10, 5, 20, 25, 30, 40) if chain_retry else
                    (20, 15, 10, 5, 25, 30, 40))
        for horizon in horizons:
            if horizon > len(controls):
                continue
            prefix = PrefixPlan(
                env.tick, path[:horizon + 1], controls[:horizon],
                'progress_task_repair', f'static_task_repair_h{horizon}')
            check, _, _ = prefix.verify(
                env.safety, env.ego, current, env.belief)
            progress = float(origin - np.linalg.norm(
                np.asarray(prefix.path)[:, :2] - goal, axis=1).min())
            end_heading = float(np.arctan2(
                goal[1] - prefix.path[-1, 1], goal[0] - prefix.path[-1, 0]))
            end_heading_error = float(abs((end_heading - prefix.path[-1, 2] +
                np.pi) % (2 * np.pi) - np.pi))
            attempts.append(dict(horizon=horizon, valid=bool(check.get('valid', False)),
                                 progress=progress,
                                 future_progress=future_progress,
                                 heading_error=end_heading_error,
                                 static=check.get('static'), full=check.get('full'),
                                 immediate=check.get('immediate'),
                                 reason=check.get('reason')))
            # A moving vehicle may need a short, safe reorientation before
            # any prefix point gets closer to the goal.  Accept a >=1 s
            # prefix when the checked static route has substantial future
            # progress; the prefix itself still goes through the full current
            # belief and queue admission checks, and is not a safety
            # certificate for the unexecuted suffix.
            future_turn = bool(
                horizon >= 10 and future_progress >= .5 and
                detail.get('static_margin', -np.inf) >= 0.)
            if check.get('valid', False) and (progress >= .05 or future_turn):
                prefix.execution_horizon = horizon
                prefix._progress_watchdog_route_path = path.copy()
                prefix._progress_watchdog_route_controls = controls.copy()
                prefix._progress_watchdog_route_tick = int(env.tick)
                prefix._progress_watchdog_static_margin = float(
                    detail.get('static_margin', 0.))
                summary.update(plan=prefix, horizon=horizon,
                              goal_progress=progress,
                              selection_progress=max(progress, future_progress),
                              future_goal_progress=future_progress,
                              future_turn=future_turn,
                              heading_error=end_heading_error,
                              check=check, prefix_attempts=attempts)
                return summary
        summary.update(plan=None, reason='no_checked_prefix_with_progress',
                       prefix_attempts=attempts)
        return summary
    except Exception as exc:
        return dict(found=False, plan=None, reason='task_repair_exception',
                    error=repr(exc), hidden_truth_used=False,
                    dynamic_certificate=False)


class ProgressAdviser(Adviser):
    """Historical adviser worker plus a parent-side watchdog progress gate."""

    def __init__(self, env, model_root, pessimism=.5, threshold=.02):
        self._progress_env = env
        self._watchdog_active = False
        super().__init__(env, model_root, pessimism=pessimism, threshold=threshold)

    def start(self, env):
        # A normal goal-program rejection already has its historical
        # fallback policy.  Only an explicit progress-watchdog trigger may
        # activate parent-side candidate reranking; otherwise merely enabling
        # the experiment must be behaviorally dormant.
        self._watchdog_active = bool(
            getattr(env, 'progress_watchdog_force_prefix', False) or
            getattr(env, '_progress_watchdog_pending_trigger', None) is not None)
        return super().start(env)

    def receive(self, wait_s):
        result = super().receive(wait_s)
        if result is None or not self._watchdog_active:
            return result
        self._watchdog_active = False
        if not result.get('choice', 0) or result.get('plan') is None:
            return result
        env = self._progress_env
        goal = np.asarray(env.goal[:2], dtype=float)
        origin = float(np.linalg.norm(np.asarray(env.ego[:2]) - goal))
        plans = result.get('candidate_plans')
        if plans:
            progress = []
            metadata = []
            for plan in plans:
                path = np.asarray(plan.path, dtype=float)
                distances = np.linalg.norm(path[:, :2] - goal, axis=1)
                progress.append(float(origin - distances.min()))
                controls = np.asarray(plan.controls, dtype=float)
                metadata.append(dict(
                    source=getattr(plan, 'source', None),
                    first=controls[0].tolist() if len(controls) else None,
                    max_abs_steer=float(np.max(np.abs(controls[:, 1]))) if len(controls) else 0.,
                    max_speed=float(np.max(path[:, 3])) if len(path) else 0.,
                ))
            selected = int(np.argmax(progress))
            result.setdefault('selection', {})['watchdog_candidate_progress'] = progress
            result['selection']['watchdog_candidate_metadata'] = metadata
            allowed, gate = _fallback_progress_gate(env)
            if gate is not None:
                result['selection']['watchdog_fallback_gate'] = gate
            if not allowed:
                result['selection']['watchdog_gate_rejected'] = True
                result['choice'] = 0
                result['plan'] = None
                result['option'] = -1
                result['selection']['watchdog_abstained_gate'] = True
                result['selection']['progress_reranked_fallback'] = False
                return result
            if progress[selected] >= .05:
                result['choice'] = selected + 1
                result['plan'] = plans[selected]
                options = (result.get('bank', {}).get('selected') or [])
                result['option'] = options[selected] if selected < len(options) else result.get('option', -1)
                result['selection'].update(selected=selected + 1,
                    watchdog_progress_selected=True,
                    progress_reranked_fallback=True)
                return result
            progress = max(progress, default=0.)
        else:
            path = np.asarray(result['plan'].path, dtype=float)
            distances = np.linalg.norm(path[:, :2] - goal, axis=1)
            progress = float(origin - distances.min())
            result.setdefault('selection', {})['watchdog_progress'] = dict(
                origin_distance=origin, best_distance=float(distances.min()),
                goal_progress=progress)
        if progress < .05:
            result['choice'] = 0
            result['plan'] = None
            result['option'] = -1
            result['selection'].update(selected=0,
                watchdog_abstained_no_goal_progress=True,
                progress_reranked_fallback=True)
        return result


def _rerank_result(result, env):
    """Apply the progress gate to one already-computed adviser result."""
    if result is None:
        return result
    task_repair = getattr(env, '_progress_task_repair_candidate', None) or {}
    task_plan = task_repair.get('plan')
    if ((not result.get('choice', 0) or result.get('plan') is None) and
            task_plan is None):
        return result
    goal = np.asarray(env.goal[:2], dtype=float)
    origin = float(np.linalg.norm(np.asarray(env.ego[:2]) - goal))
    plans = list(result.get('candidate_plans') or [])
    if task_plan is not None:
        plans.append(task_plan)
    if plans:
        progress = []
        metadata = []
        for index, plan in enumerate(plans):
            path = np.asarray(plan.path, dtype=float)
            measured_progress = float(origin - np.linalg.norm(
                path[:, :2] - goal, axis=1).min())
            worker_task_repair = bool(getattr(
                plan, '_progress_watchdog_task_repair', False))
            if (worker_task_repair and
                    getattr(plan, '_progress_watchdog_selection_progress', None) is not None):
                progress.append(float(plan._progress_watchdog_selection_progress))
            elif (task_plan is not None and index == len(plans) - 1 and
                    task_repair.get('selection_progress') is not None):
                progress.append(float(task_repair['selection_progress']))
            else:
                progress.append(measured_progress)
            controls = np.asarray(plan.controls, dtype=float)
            metadata.append(dict(
                source=getattr(plan, 'source', None),
                first=controls[0].tolist() if len(controls) else None,
                max_abs_steer=float(np.max(np.abs(controls[:, 1]))) if len(controls) else 0.,
                max_speed=float(np.max(path[:, 3])) if len(path) else 0.,
            ))
            if worker_task_repair:
                metadata[-1].update(
                    task_repair=True,
                    task_repair_check=getattr(plan, '_progress_watchdog_check', None),
                    task_repair_search=getattr(plan, '_progress_watchdog_search', None),
                    task_repair_future_progress=getattr(
                        plan, '_progress_watchdog_future_progress', None))
        if task_plan is not None:
            metadata[-1].update(
                task_repair=True,
                task_repair_horizon=task_repair.get('horizon'),
                task_repair_check=task_repair.get('check'),
                task_repair_search=task_repair.get('search'))
        selected = int(np.argmax(progress))
        result.setdefault('selection', {})['watchdog_candidate_progress'] = progress
        result['selection']['watchdog_candidate_metadata'] = metadata
        allowed, gate = _fallback_progress_gate(env)
        if gate is not None:
            result['selection']['watchdog_fallback_gate'] = gate
        selected_plan = plans[selected]
        task_repair_allowed = bool(
            (getattr(selected_plan, '_progress_watchdog_task_repair', False) and
             getattr(selected_plan, '_progress_watchdog_selection_progress', 0.) >= .05 and
             getattr(selected_plan, '_progress_watchdog_check', {}).get('valid', False)) or
            (task_plan is not None and
             task_repair.get('selection_progress', task_repair.get('goal_progress', 0.)) >= .05 and
             task_repair.get('check', {}).get('valid', False)))
        if task_repair_allowed and not allowed:
            # A checked public-map task path is a distinct escape contract.
            # It may turn before approaching the goal, so the ordinary
            # heading gate is not used for this candidate; all queue and
            # dynamic-belief checks remain mandatory.
            allowed = True
            result['selection']['watchdog_task_repair_gate_override'] = True
        if not allowed:
            result['selection']['watchdog_gate_rejected'] = True
            result['choice'] = 0
            result['plan'] = None
            result['option'] = -1
            result['selection']['watchdog_abstained_gate'] = True
            result['selection']['progress_reranked_fallback'] = False
            return result
        if progress[selected] >= .05:
            result['choice'] = selected + 1
            result['plan'] = plans[selected]
            options = result.get('bank', {}).get('selected') or []
            if (getattr(selected_plan, '_progress_watchdog_task_repair', False) or
                    (task_plan is not None and selected == len(plans) - 1)):
                result['option'] = -1001
                result['selection']['watchdog_task_repair_selected'] = True
                progress_watchdog_enable_chain(env)
                _remember_progress_task_route(env, selected_plan)
                result['selection']['watchdog_task_repair_chain_max_uses'] = 4
            else:
                result['option'] = options[selected] if selected < len(options) else result.get('option', -1)
            result['selection'].update(selected=selected + 1,
                watchdog_progress_selected=True, progress_reranked_fallback=True)
            return result
        result['selection'].update(selected=0,
            watchdog_abstained_no_goal_progress=True, progress_reranked_fallback=True)
    else:
        path = np.asarray(result['plan'].path, dtype=float)
        progress = float(origin - np.linalg.norm(path[:, :2] - goal, axis=1).min())
        result.setdefault('selection', {})['watchdog_progress'] = dict(
            origin_distance=origin, goal_progress=progress)
        if progress >= .05:
            return result
    result['choice'] = 0
    result['plan'] = None
    result['option'] = -1
    return result


class ProgressWatchdogJointObservedReserveEnv(JointObservedReserveEnv):
    """Joint observed/reserve controller used only when explicitly enabled."""

    def configure_adviser(self, model_root, matched_current=False, cutoff_ms=60.):
        super().configure_adviser(model_root, matched_current, cutoff_ms)
        self._progress_primary_model_root = model_root

    def configure_reserve_model(self, model_root, matched_current=False,
                                single_undetected_maneuver=False):
        super().configure_reserve_model(model_root, matched_current,
                                        single_undetected_maneuver)
        self._progress_reserve_model_root = model_root

    def configure_observed_model(self, root, matched_current=False):
        super().configure_observed_model(root, matched_current)
        names = ['adviser_candidate_kind', 'adviser_choice_rule',
                 'adviser_maximum_candidates', 'adviser_revalidate_unchanged',
                 'adviser_rebuild_late_return']
        saved = {name: getattr(self, name, None) for name in names}
        try:
            goal_program = getattr(self, 'observed_goal_program', False)
            self.adviser_candidate_kind = (
                'observed_goal_or_prefix' if goal_program and
                getattr(self, 'goal_program_prefix_fallback', False) else
                'observed_goal_program' if goal_program else 'observed_prefix_fast')
            self.adviser_choice_rule = (
                'learned_observed'
                if goal_program and getattr(self, 'watchdog_learned_fallback', False)
                else 'task_first' if goal_program else 'learned_observed'
            )
            self.adviser_maximum_candidates = 6
            self.adviser_revalidate_unchanged = False
            self.adviser_rebuild_late_return = False
            self._progress_observed_model_root = root
        finally:
            for name, value in saved.items():
                setattr(self, name, value)
        # The observed worker is initialized with the hybrid
        # goal-or-prefix candidate generator.  A watchdog reserve query must
        # use that worker after an undetected return has already committed;
        # the ordinary reserve worker was initialized as conditional_return
        # and cannot manufacture the missing prefix fallback.
        self._progress_watchdog_adviser = self.observed_adviser
        self._progress_watchdog_adviser_matched_current = matched_current

    def _activate_progress_adviser(self, phase):
        adviser = (getattr(self, '_progress_watchdog_adviser', None)
            if phase == 'reserve' and
            getattr(self, '_progress_watchdog_use_observed_adviser', False)
            else self.reserve_adviser if phase == 'reserve' else self.observed_adviser)
        if adviser is None:
            return
        if not hasattr(adviser, '_progress_original_receive'):
            adviser._progress_original_receive = adviser.receive
            def receive_once(this, wait_s):
                result = this._progress_original_receive(wait_s)
                if getattr(self, '_progress_adviser_active', False):
                    self._progress_adviser_active = False
                    return _rerank_result(result, self)
                return result
            adviser.receive = MethodType(receive_once, adviser)
        self._progress_adviser_active = True

    def build_progress_watchdog_result(self):
        """Build a parent-side task-repair result after the default is queued."""
        began = perf_counter()
        trigger = getattr(self, '_progress_watchdog_pending_trigger', None) or {}
        viability = trigger.get('reason') == 'contract_horizon_below_braking_reserve'
        default_horizon = int(self.adviser_detail.get('actual_default_moving_horizon', 0))

        def keep_default(reason):
            elapsed = 1000 * (perf_counter() - began)
            return dict(choice=0, plan=None, option=-1,
                selection=dict(selected=0, watchdog_viability_abstained=reason,
                    actual_default_horizon=default_horizon,
                    old_model_prediction_not_used=True),
                bank=dict(total=0, valid=0, selected=[], hidden_truth_used=False),
                advice_kind='observed_prefix_fast', source_tick=int(self.tick),
                state=self.ego.copy(), current=self.current.copy(),
                support=self.belief.active.copy(), bank_ms=elapsed, worker_ms=elapsed)

        if viability and default_horizon >= int(trigger['braking_intervals']) + 1:
            return keep_default('actual_default_already_restores_horizon')
        candidate = _build_progress_task_repair(self)
        self._progress_task_repair_summary = {
            key: value for key, value in candidate.items() if key != 'plan'}
        plan = candidate.get('plan')
        if plan is None:
            return keep_default('no_current_checked_repair') if viability else None
        if viability and (int(candidate.get('horizon', 0)) <= default_horizon or
                int(candidate.get('horizon', 0)) < int(trigger['braking_intervals'])):
            return keep_default('repair_does_not_restore_horizon_reserve')
        _remember_progress_task_route(self, plan)
        progress_watchdog_enable_chain(self)
        current = self.current.copy()
        elapsed = 1000 * (perf_counter() - began)
        progress = float(candidate.get(
            'selection_progress', candidate.get('goal_progress', 0.)))
        selection = dict(
            selected=1, old_model_prediction_not_used=True,
            factual_forced_choice=True, actual_default_only_features=True,
            goal_or_preserved_prefix=True, preserved_prefix_fallback=True,
            forced_after_goal_rejection=True,
            watchdog_candidate_progress=[progress],
            watchdog_task_repair_selected=True,
            watchdog_task_repair_gate_override=True,
            watchdog_task_repair_chain_max_uses=4,
            progress_reranked_fallback=True)
        return dict(
            choice=1, plan=plan, option=-1001,
            selection=selection,
            bank=dict(total=1, valid=1, selected=[-1001],
                      progress_task_repair=True, hidden_truth_used=False),
            advice_kind='observed_prefix_fast',
            source_tick=int(self.tick), state=self.ego.copy(),
            current=current, support=self.belief.active.copy(),
            bank_ms=elapsed, worker_ms=elapsed)

    def close(self):
        return super().close()

    @contextmanager
    def _patched_reserve_trigger(self):
        """Inject one progress trigger only during the historical decision."""
        original = reserve_module.reserve_trigger

        def patched(env):
            normal = original(env)
            chain_retry = bool(
                getattr(env, '_progress_watchdog_task_repair_chain', False) and
                getattr(env, 'progress_watchdog', False) and
                env.primary_finished and not env.belief.detected_ever and
                env.tick >= 100 and env.stalled_ticks >= 12)
            if normal is not None and not chain_retry:
                return normal
            if (getattr(env, 'progress_watchdog', False) and
                    env.primary_finished and not env.belief.detected_ever and
                    env.tick >= 100 and
                    env.stalled_ticks >= 12):
                holding = (env.contract_until is not None and
                           env.tick < env.contract_until)
                trigger = progress_watchdog_trigger(
                    env, detected=False, min_age_tick=50, min_stalled=25,
                    commit=not holding)
                if trigger is not None:
                    if holding:
                        # Preserve the current queue contract.  The candidate
                        # is remembered for diagnostics and will be regenerated
                        # and committed after the prefix expires.
                        env._progress_watchdog_deferred_trigger = trigger
                        return None
                    env._progress_watchdog_deferred_trigger = None
                    if not hasattr(env, '_progress_watchdog_reserve_swap'):
                        env._progress_watchdog_reserve_swap = (
                            env.reserve_adviser, env.reserve_match)
                        env.reserve_adviser = getattr(
                            env, '_progress_watchdog_adviser', env.reserve_adviser)
                        env.reserve_match = getattr(
                            env, '_progress_watchdog_adviser_matched_current',
                            env.reserve_match)
                    env._progress_watchdog_use_observed_adviser = True
                    # Generate the task-repair result after the real default
                    # has been queued; this leaves the parent CPU budget for
                    # the bounded search and avoids competing with it before
                    # the 80 ms dispatch deadline.
                    if not hasattr(env, '_progress_watchdog_start_after_default_swap'):
                        env._progress_watchdog_start_after_default_swap = getattr(
                            env, 'adviser_start_after_default', False)
                    env.adviser_start_after_default = True
                    env._progress_watchdog_parent_repair = True
                    env._activate_progress_adviser('reserve')
                    env.progress_watchdog_force_prefix = True
                    env.goal_program_force_prefix_fallback = True
                    env._progress_watchdog_pending_trigger = trigger
                    # The two-interval reserve stall probe is useful for
                    # ordinary braking recovery but is too short to expose a
                    # real task-progress maneuver.  Let the hybrid worker try
                    # the normal 10->5->2 prefix cascade, then let the parent
                    # apply the public-progress gate.
                    env.adviser_horizon = 10
                    env.export_candidate_plans = True
                    env._progress_watchdog_export_candidates = True
                    if env.reserve_finished:
                        env.reserve_finished = False
                        env.adviser_attempts = 0
                    return trigger
                return normal
            return normal

        reserve_module.reserve_trigger = patched
        try:
            yield
        finally:
            reserve_module.reserve_trigger = original

    def early_opportunity(self):
        # A committed undetected return normally suppresses all later reserve
        # advice.  A public-progress watchdog is the explicit exception: it
        # is allowed to query one reserve candidate after the current queue
        # contract is no longer holding.  The candidate still goes through
        # post-default queue compatibility, deadline and safety admission.
        if (getattr(self, '_progress_watchdog_parent_repair', False) and
                getattr(self, '_progress_watchdog_pending_trigger', None) is not None):
            # The feedback contract may have lost its original online
            # reference while the vehicle is circling.  A pending public
            # progress trigger is already the phase decision; allow the
            # post-default parent builder to run so it can construct the
            # checked task-repair prefix without relying on that stale route.
            return True
        if (getattr(self, '_progress_watchdog_allow_reserve', False) and
                not self.belief.detected_ever):
            from .reserve_contract_adviser import ReserveAdviserEnv
            return ReserveAdviserEnv.early_opportunity(self)
        if (getattr(self, 'progress_watchdog', False) and
                self.belief.detected_ever and self.observed_prefix_done and
                self.online_reference is not None and self.tick >= 100 and
                self.stalled_ticks >= 12):
            start = getattr(self, '_observed_progress_watchdog_start_tick', self.tick + 1)
            pending = progress_watchdog_trigger(self, detected=True,
                min_age_tick=start + 20, min_stalled=25)
            if pending is not None:
                self._activate_progress_adviser('observed')
                self._progress_watchdog_pending_trigger = pending
                self.observed_prefix_done = False
                self.observed_adviser_next = self.tick
                self.goal_program_force_prefix_fallback = True
                self.progress_watchdog_force_prefix = True
                return True
        return super().early_opportunity()

    def finish_observed_advice(self, control, timing, active_goal, renew,
                               committed, version):
        pending = getattr(self, '_progress_watchdog_pending_trigger', None)
        result = super().finish_observed_advice(
            control, timing, active_goal, renew, committed, version)
        event = timing.get('critical_contract')
        bank_valid = (event.get('bank') or {}).get('valid') if event is not None else None
        goal_search = (event.get('bank') or {}).get('goal_program_search') if event is not None else None
        goal_search = goal_search or {}
        static_complete = (goal_search.get('goal_program') or {}).get('static_complete')
        feedback_start_allowed = bool(
            event is not None and event.get('choice', 0) == 0 and
            ((bank_valid is not None and int(bank_valid) <= 64) or
             static_complete == 1))
        feedback_already_admitted = bool(
            event is not None and
            event.get('control_contract') == 'observed_goal_program_feedback' and
            event.get('execution_admission', {}).get('first_command_scheduled', False))
        if (getattr(self, 'goal_program_feedback_continuation', False) and
                self.belief.detected_ever and
                not getattr(self, '_goal_feedback_continuation_started', False) and
                (feedback_start_allowed or feedback_already_admitted)):
            # Start rolling feedback when the public candidate bank is thin,
            # or record that a goal-program feedback contract was admitted.
            # Healthy detected tasks keep their original selection path until
            # a real goal/feedback contract exists.
            self._goal_feedback_continuation_started = True
            if not feedback_already_admitted:
                self.rolling_detected = True
                self.online_event_driven = True
                self.online_next = self.tick
                self.observed_detection_route_repaired = False
                self.observed_detection_repair_next = self.tick
            timing['goal_program_feedback_continuation_start'] = dict(
                source_tick=int(self.tick), current_observation_used=True,
                selected_choice=None if event is None else event.get('choice'),
                hidden_truth_used=False,
                contract_scope='rolling_detected_recourse')
        if event is not None and event.get('parallel_adviser'):
            admitted = event.get('execution_admission', {}).get('first_command_scheduled', False)
            goal_unavailable = bool(
                getattr(self, 'goal_program_feedback_continuation', False) and
                self.belief.detected_ever and event.get('choice', 0) == 0 and
                bank_valid is not None and int(bank_valid) <= 91 and
                (goal_search.get('goal_program') or {}).get('static_complete') == 0)
            collapse_trigger = bool(
                getattr(self, 'goal_program_feedback_continuation', False) and
                self.belief.detected_ever and event.get('choice', 0) == 0 and
                bank_valid is not None and int(bank_valid) <= 8 and
                getattr(self, '_progress_watchdog_pending_trigger', None) is None)
            if ((goal_unavailable or collapse_trigger) and
                    getattr(self, '_progress_watchdog_pending_trigger', None) is None):
                # A detected bank that has collapsed to only a handful of
                # current-belief-valid options, or a goal witness that has no
                # checked complete candidate, is an observable execution
                # signal. Arm the same checked task-repair path before the
                # remaining route disappears; no hidden outcome label is
                # consulted.
                collapse = dict(
                    reason=('observed_goal_program_unavailable'
                            if goal_unavailable else
                            'observed_candidate_bank_collapse'),
                    source_tick=int(self.tick), detected=True,
                    valid_candidates=None if bank_valid is None else int(bank_valid),
                    checked_goal_candidates=goal_search.get('checked_complete'),
                    hidden_truth_used=False,
                    future_service_used=False)
                self._progress_watchdog_pending_trigger = collapse
                self._progress_watchdog_parent_repair = True
                self.progress_watchdog_force_prefix = True
                self.goal_program_force_prefix_fallback = True
                self.rolling_detected = False
                if self.contract_until is not None and self.tick < self.contract_until:
                    self._progress_watchdog_shortened_contract = dict(
                        original_contract_until=int(self.contract_until),
                        original_prefix_until=int(self.prefix_until))
                    self.contract_until = self.tick + 1
                    self.prefix_until = min(int(self.prefix_until), self.tick + 1)
                event['progress_watchdog'] = collapse
                event['progress_watchdog_prefix_fallback'] = True
                timing['observed_candidate_bank_collapse'] = collapse
            if admitted and getattr(self, '_observed_progress_watchdog_start_tick', None) is None:
                self._observed_progress_watchdog_start_tick = self.tick
            if pending is not None:
                event['progress_watchdog'] = pending
                event.pop('goal_prefix_fallback_after_rejected_goal', None)
                event['progress_watchdog_prefix_fallback'] = bool(
                    event.get('selection', {}).get('forced_after_goal_rejection', False))
                if event.get('choice', 0) == 0 or admitted:
                    self.observed_prefix_done = True
        if pending is not None:
            # A detected watchdog probe may be issued while the currently
            # admitted rolling prefix still owns the queue.  No event means
            # that the parent builder was correctly deferred; keep the
            # trigger armed until the contract expires instead of silently
            # discarding the only recovery opportunity.
            completed = bool(
                event is not None and
                (event.get('choice', 0) == 0 or
                 event.get('execution_admission', {}).get(
                     'first_command_scheduled', False)))
            if completed:
                self.progress_watchdog_force_prefix = False
                self.goal_program_force_prefix_fallback = False
                self._progress_watchdog_pending_trigger = None
        return result

    def decide(self, observation):
        viability_probe = viability_trigger(self)
        if viability_probe is not None:
            names = ('rolling_detected', 'online_event_driven',
                'observed_prefix_done', 'observed_adviser_next', 'observed_attempts',
                'adviser_attempts', 'goal_program_force_prefix_fallback',
                'progress_watchdog_force_prefix', '_goal_feedback_continuation_started')
            self._viability_watchdog_restore_state = {
                name: (hasattr(self, name), getattr(self, name, None)) for name in names}
            self._viability_watchdog_prior_prefix = (
                self.prefix_plan, self.prefix_until, self.contract_until)
            self._progress_watchdog_pending_trigger = viability_probe
            self._progress_watchdog_parent_repair = True
            self.progress_watchdog_force_prefix = True
            self.goal_program_force_prefix_fallback = True
            self.rolling_detected = False
            # Preserve this interval's pinned input. The next boundary may
            # replace the dwindling prefix through default-first admission.
            if self.contract_until is not None and self.tick < self.contract_until:
                self.contract_until = self.tick + 1
                self.prefix_until = min(int(self.prefix_until), self.tick + 1)
            self.observed_adviser_next = self.tick
        fallback_probe = bool(
            getattr(self, 'progress_watchdog', False) and
            getattr(self, 'progress_watchdog_force_prefix', False))
        if fallback_probe:
            self._activate_progress_adviser('observed')
            self.export_candidate_plans = True
        detected_feedback_watchdog = bool(
            getattr(self, 'progress_watchdog', False) and
            getattr(self, 'goal_program_feedback_continuation', False) and
            self.belief.detected_ever and
            getattr(self, 'rolling_detected', False) and
            self.tick >= 100 and getattr(self, 'stalled_ticks', 0) >= 12)
        if self.belief.detected_ever and not (detected_feedback_watchdog or fallback_probe):
            try:
                return super().decide(observation)
            finally:
                if fallback_probe:
                    self.export_candidate_plans = False
        pending_before = getattr(self, '_progress_watchdog_pending_trigger', None)
        detected_watchdog_probe = None
        if detected_feedback_watchdog:
            # The original detected path returned before updating watchdog
            # state.  Once a rolling feedback contract has admitted a prefix,
            # keep a public-progress probe alive so circling or retreating can
            # open the same bounded task-repair contract as the undetected
            # path.  The probe is outcome-free and does not consume a repair
            # attempt until the parent admission path actually commits it.
            detected_watchdog_probe = progress_watchdog_trigger(
                self, detected=True,
                min_age_tick=max(100, int(getattr(
                    self, '_observed_progress_watchdog_start_tick', 0)) + 20),
                min_stalled=12, commit=False)
            if detected_watchdog_probe is not None:
                self._progress_watchdog_pending_trigger = detected_watchdog_probe
                self._progress_watchdog_parent_repair = True
                self.progress_watchdog_force_prefix = True
                self.goal_program_force_prefix_fallback = True
                # Stop extending the currently stalled rolling prefix.  The
                # existing queue remains authoritative until its contract
                # expires; once it does, the pending parent repair can be
                # admitted through the normal post-default path.
                self.rolling_detected = False
                # The feedback prefix is rechecked on every cycle, so a
                # public-progress failure may end this finite contract at the
                # next control boundary. Keep the current command for this
                # interval, then let the pending repair compete through the
                # ordinary default-first admission path. This avoids
                # extending a demonstrably regressing route while never
                # replacing the command in the middle of the dispatch.
                if self.contract_until is not None and self.tick < self.contract_until:
                    self._progress_watchdog_shortened_contract = dict(
                        original_contract_until=int(self.contract_until),
                        original_prefix_until=int(self.prefix_until))
                    self.contract_until = self.tick + 1
                    self.prefix_until = min(int(self.prefix_until), self.tick + 1)
                self.observed_adviser_next = self.tick
                self._activate_progress_adviser('observed')
                self.export_candidate_plans = True
        elif fallback_probe and self.belief.detected_ever:
            # A previously committed detected repair is being applied through
            # the normal observed post-default path.
            self._progress_watchdog_parent_repair = True
        rearm_watchdog = bool(
            getattr(self, 'progress_watchdog', False) and
            getattr(self, 'primary_finished', False) and
            not self.belief.detected_ever and
            self.tick >= 100 and
            getattr(self, 'stalled_ticks', 0) >= 12)
        if rearm_watchdog:
            self.reserve_finished = False
            self.adviser_attempts = 0
        watchdog_probe = None
        if rearm_watchdog:
            before_probe = dict(getattr(self, '_progress_watchdog_state', {}))
            watchdog_probe = progress_watchdog_trigger(
                self, detected=False, min_age_tick=50, min_stalled=25,
                commit=False)
            self._progress_watchdog_state = before_probe
        self._progress_watchdog_allow_reserve = rearm_watchdog
        self._progress_task_repair_candidate = None
        self._progress_task_repair_summary = None
        try:
            with self._patched_reserve_trigger():
                result = super().decide(observation)
        finally:
            self._progress_watchdog_allow_reserve = False
            swap = getattr(self, '_progress_watchdog_reserve_swap', None)
            if swap is not None:
                self.reserve_adviser, self.reserve_match = swap
                self._progress_watchdog_reserve_swap = None
            self._progress_watchdog_use_observed_adviser = False
            self._progress_watchdog_parent_repair = False
            if hasattr(self, '_progress_watchdog_start_after_default_swap'):
                self.adviser_start_after_default = (
                    self._progress_watchdog_start_after_default_swap)
                del self._progress_watchdog_start_after_default_swap
            if getattr(self, '_progress_watchdog_export_candidates', False):
                self.export_candidate_plans = False
                self._progress_watchdog_export_candidates = False
            candidate = getattr(self, '_progress_task_repair_candidate', None)
            if candidate is not None:
                self._progress_task_repair_summary = {
                    key: value for key, value in candidate.items()
                    if key != 'plan'}
            self._progress_task_repair_candidate = None
        pending = pending_before or getattr(self, '_progress_watchdog_pending_trigger', None)
        if rearm_watchdog and pending is None:
            # The public progress gate did not fire; restore the historical
            # single-undetected reserve state exactly.
            self.reserve_finished = True
        if fallback_probe:
            self.export_candidate_plans = False
        event = result[1].get('critical_contract')
        if pending is not None and event is not None:
            event['progress_watchdog'] = pending
            event['progress_watchdog_prefix_fallback'] = bool(
                event.get('selection', {}).get('forced_after_goal_rejection', False))
            self.progress_watchdog_force_prefix = False
            self.goal_program_force_prefix_fallback = False
            self._progress_watchdog_pending_trigger = None
        if ((event is not None or result[1].get('parallel_adviser', {}).get('attempted')) and
                hasattr(self, '_viability_watchdog_restore_state')):
            admitted = (event or {}).get('execution_admission', {}).get('first_command_scheduled', False)
            if not admitted:
                # A rejected repair does not silently disable the original
                # feedback controller on later observations.
                for name, (existed, value) in self._viability_watchdog_restore_state.items():
                    if existed:
                        setattr(self, name, value)
                    elif hasattr(self, name):
                        delattr(self, name)
                prior, prior_until, prior_contract = self._viability_watchdog_prior_prefix
                if self.prefix_plan is prior:
                    self.prefix_until, self.contract_until = prior_until, prior_contract
                self._progress_watchdog_pending_trigger = None
                self.online_next = min(self.online_next, self.tick + 1)
            result[1]['contract_viability_repair_admitted'] = admitted
            del self._viability_watchdog_restore_state
            del self._viability_watchdog_prior_prefix
        if getattr(self, 'progress_watchdog', False):
            result[1]['contract_viability_watchdog'] = viability_probe
            result[1]['progress_watchdog_state'] = progress_watchdog_state(self)
            result[1]['progress_watchdog_rearm_candidate'] = rearm_watchdog
            result[1]['progress_watchdog_probe'] = watchdog_probe
            result[1]['progress_watchdog_detected_probe'] = detected_watchdog_probe
            result[1]['progress_watchdog_deferred_trigger'] = getattr(
                self, '_progress_watchdog_deferred_trigger', None)
            if getattr(self, '_progress_task_repair_summary', None) is not None:
                result[1]['progress_task_repair'] = self._progress_task_repair_summary
        return result
