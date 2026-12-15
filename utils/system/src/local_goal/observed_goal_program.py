"""Concrete goal-reaching inputs, renewed against received occupancy windows.

A complete known-static input program supplies a task-completion witness.
Only the current observation window is checked dynamically; later observations
can reject the remainder. This is not a persistent dynamic safety certificate.
"""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .conditional_return import ConditionalReturnPlan
from .path_braking_recourse import PrefixPlan
from .path_tracking_native import rollout
from src.stage3e.execution import prediction


class ObservedGoalProgram(PrefixPlan):
    window = 10

    @property
    def execution_horizon(self):
        return len(self.controls) - 1

    def verify(self, safety, state, current, belief):
        recover = (getattr(self, 'renew_after_stop', False) or
                   getattr(self, 'moving_renewal', False))
        if recover:
            cached = getattr(self, '_received_queue_cache', None)
            fields = [np.asarray(state), np.asarray(current), belief.active, belief.memory, belief.expiry]
            if cached is not None and cached[0] == belief.tick and all(
                    np.array_equal(x, y) for x, y in zip(fields, cached[1], strict=True)):
                detail, path, inputs = cached[2]
                return dict(detail, same_received_queue_check_reused=True), path, inputs
        result = self.verify_received(safety, state, current, belief)
        if recover:
            self._received_queue_cache = (belief.tick, [np.asarray(x).copy() for x in fields], result)
        return result

    def adopt(self, renewed):
        self.tick, self.path, self.controls = renewed.tick, renewed.path, renewed.controls
        self.stop_backup = renewed.stop_backup
        self.completion_witness = renewed.completion_witness
        self.braking_started = False

    def verify_received(self, safety, state, current, belief):
        detail, path, inputs = ConditionalReturnPlan.verify(self, safety, state, current, belief)
        if getattr(self, 'moving_renewal', False) and not detail['valid']:
            previous = dict(detail)
            view = SimpleNamespace(cfg=safety.cfg, ego=np.asarray(state), current=np.asarray(current),
                safety=safety, map=safety.map, belief=belief, tick=belief.tick)
            renewed, renewal = propose(view, self.reference, verify_output=False,
                speed_reserve=getattr(self, 'moving_renewal_speed_reserve', False))
            if renewed is not None:
                # Preserve a moving task continuation. A stationary stopping
                # tail is not assumed to be invariant against a moving target.
                self.tick, self.path, self.controls = renewed.tick, renewed.path, renewed.controls
                self.completion_witness = renewed.completion_witness
                detail, path, inputs = ConditionalReturnPlan.verify(self, safety, state, current, belief)
                detail.update(moving_goal_renewed=True, rejected_program=previous,
                    moving_goal_renewal=renewal)
            else:
                detail.update(moving_goal_renewed=False, moving_goal_renewal=renewal)
        if getattr(self, 'stopping_backup_enabled', False):
            if getattr(self, 'braking_started', False):
                detail, path, inputs = self.stop_backup.verify(safety, state, current, belief)
                detail.update(goal_program_braking=True, source=self.source)
                if getattr(self, 'renew_after_stop', False) and (state[3] <= .05 or not detail['valid']):
                    view = SimpleNamespace(cfg=safety.cfg, ego=np.asarray(state), current=np.asarray(current),
                        safety=safety, map=safety.map, belief=belief, tick=belief.tick)
                    renewed, renewal = propose(view, self.reference, stopping_backup=True, verify_output=False)
                    if renewed is not None:
                        self.adopt(renewed)
                        detail, path, inputs = ConditionalReturnPlan.verify(self, safety, state, current, belief)
                        detail.update(verified_stop_backup=True, renewed_after_stop=renewal)
                    elif state[3] == 0. and current[0] <= 0.:
                        from .goal_program_stopping import StoppingWitness
                        commands = np.repeat(np.asarray(current)[None], 12, axis=0)
                        stopped = prediction(state, commands, safety.cfg)
                        assert (stopped[:, 3] == 0.).all()
                        hold = StoppingWitness(belief.tick, stopped, commands,
                            'goal_program_waiting', 'renew_from_rest')
                        check, hold_path, hold_inputs = hold.verify(safety, state, current, belief)
                        if check['valid']:
                            self.stop_backup = hold
                            detail, path, inputs = check, hold_path, hold_inputs
                            detail.update(goal_program_waiting=True, source=self.source,
                                no_current_goal_program=renewal)
            else:
                from .goal_program_stopping import witnesses
                stop = None
                if detail['valid']:
                    stop = witnesses(safety, state, current, belief, inputs[1:2])[0]
                if stop is not None:
                    self.stop_backup = stop
                    detail['verified_stop_backup'] = True
                else:
                    view = SimpleNamespace(cfg=safety.cfg, ego=np.asarray(state), current=np.asarray(current),
                        safety=safety, map=safety.map, belief=belief, tick=belief.tick)
                    renewed, renewal = propose(view, self.reference, stopping_backup=True, verify_output=False)
                    if renewed is not None:
                        self.adopt(renewed)
                        detail, path, inputs = ConditionalReturnPlan.verify(self, safety, state, current, belief)
                        detail.update(verified_stop_backup=True, renewed_goal_program=renewal)
                    else:
                        previous = getattr(self, 'stop_backup', None)
                        if previous is not None:
                            check, stop_path, stop_inputs = previous.verify(safety, state, current, belief)
                            if check['valid']:
                                self.braking_started = True
                                detail, path, inputs = check, stop_path, stop_inputs
                                detail.update(goal_program_braking=True, source=self.source,
                                    failed_goal_renewal=renewal)
                        if not getattr(self, 'braking_started', False):
                            detail.update(valid=False, reason='no_verified_program_or_stopping_remainder',
                                failed_goal_renewal=renewal)
        follows_goal = not (detail.get('goal_program_braking') or detail.get('goal_program_waiting'))
        detail.update(finite_scope='observed_goal_program_current_window' if follows_goal else
            'checked_stopping_or_waiting_remainder',
            static_goal_program=follows_goal, static_goal_reference_available=True,
            positive_detection_received=bool(belief.detected_ever),
            dynamic_certificate=False, persistent_certified=False)
        return detail, path, inputs


def propose(view, reference, stopping_backup=False, verify_output=True, speed_reserve=False,
            moving_renewal=False, selection_index=None, allow_unreserved=False,
            prefer_speed_reserve=False):
    assert view.belief.detected_ever
    assert not any(hasattr(view, key) for key in ['target', 'hidden_exists', 'truth_rng', 'script'])
    began = perf_counter()
    remaining = int(view.cfg['max_steps'] - view.tick)
    detail = dict(found=False, current_observation_only=True, hidden_truth_used=False,
        dynamic_certificate=False, persistent_certified=False,
        actual_committed_input=np.asarray(view.current).tolist())
    if remaining < 25:
        return None, dict(detail, reason='insufficient_time', compute_ms=0.)
    speeds = [.5, 1., 1.5, 2.] if speed_reserve else [1., 1.5, 2.]
    pairs = [(v, lookahead, -1) for v in speeds for lookahead in [.8, 1.2, 1.8]]
    native = SimpleNamespace(cfg=view.cfg, ego=view.ego, current=view.current,
        safety=SimpleNamespace(steps=remaining - 1, goal=view.safety.goal))
    states, controls = rollout(native, reference, pairs)
    static = view.safety.static_margin(states[:, :, :2]).reshape(states.shape[:2])
    static -= states[:, :, 3].max(axis=0)[None] * view.cfg['dt'] / 2
    distance = np.linalg.norm(states[:, :, :2] - view.safety.goal, axis=-1)
    goal = (distance <= view.cfg['goal_radius']) & (states[:, :, 3] <= .25)
    static_valid = np.isfinite(static).all(0) & (static.min(0) >= -1e-6)
    complete = static_valid & goal.any(0) & (distance[-1] <= view.cfg['goal_radius'])
    view.safety.prepare(view.belief, view.map)
    window = min(ObservedGoalProgram.window + 2, len(states))
    dynamic = view.safety.adjusted(states[:window], view.tick)
    current_valid = np.isfinite(dynamic).all(axis=(0, 2)) & (dynamic.min(axis=(0, 2)) >= -1e-6)
    ids = np.flatnonzero(complete & current_valid)
    reserve_ids = None
    if speed_reserve:
        # Retain a second complete program at a lower requested speed and the
        # same tracking geometry. A merely just-in-time fastest path has no
        # demonstrated task-time reserve for a later dynamic avoidance.
        reserve_ids = {j: next((k for k in range(j - 1, -1, -1)
            if pairs[k][0] < pairs[j][0] and pairs[k][1] == pairs[j][1]
            and complete[k] and current_valid[k]), None) for j in ids}
        if not allow_unreserved:
            ids = ids[np.asarray([reserve_ids[j] is not None for j in ids], dtype=bool)]
    stops = None
    if stopping_backup:
        from .goal_program_stopping import witnesses
        stops = witnesses(view.safety, view.ego, view.current, view.belief, controls[1])
        ids = ids[np.asarray([stops[j] is not None for j in ids], dtype=bool)]
    available = [int(j) for j in ids]
    if selection_index is not None:
        assert 0 <= selection_index < len(pairs)
        ids = ids[ids == selection_index]
    detail.update(candidates=len(pairs), static_complete=int(complete.sum()),
        checked_complete=len(ids), current_window_intervals=window - 1,
        available_complete_indices=available, forced_diagnostic_index=selection_index,
        goal_steps=[int(goal[:, j].argmax()) if complete[j] else None for j in range(len(pairs))])
    plan = None
    if len(ids):
        if prefer_speed_reserve and speed_reserve:
            preferred = [int(candidate) for candidate in ids
                if reserve_ids.get(int(candidate)) is not None]
            if preferred:
                j = min(preferred, key=lambda candidate: (
                    float(pairs[candidate][0]),
                    int(goal[:, candidate].argmax())))
            else:
                j = int(ids[np.argmin(goal[:, ids].argmax(0))])
        else:
            j = int(ids[np.argmin(goal[:, ids].argmax(0))])
        # A short, low-margin witness can be statically valid yet hand off to
        # the feedback controller with an unnecessarily sharp command.  If a
        # longer checked witness is available at the same observation, prefer
        # the one with the larger static margin; this keeps the contract
        # executable without discarding the goal program altogether.
        original_j = j
        if float(static[:, j].min()) < .15 and pairs[j][1] <= .8:
            longer = [int(candidate) for candidate in ids
                if pairs[int(candidate)][1] > pairs[j][1] and
                (not speed_reserve or reserve_ids.get(int(candidate)) is not None)]
            if longer:
                j = max(longer, key=lambda candidate: (
                    float(static[:, candidate].min()),
                    -int(goal[:, candidate].argmax())))
        exact = prediction(view.ego, controls[:, j], view.cfg)
        error = float(abs(exact - states[:, j]).max())
        assert error < 1e-8
        plan = ObservedGoalProgram(view.tick, exact, controls[:, j],
            'observed_goal_program', str(pairs[j]))
        plan.stopping_backup_enabled = stopping_backup
        plan.moving_renewal = moving_renewal
        plan.moving_renewal_speed_reserve = speed_reserve
        plan.reference = np.asarray(reference).copy()
        if stopping_backup:
            plan.stop_backup = stops[j]
        if verify_output:
            checked, _, _ = plan.verify(view.safety, view.ego, view.current, view.belief)
            assert checked['valid']
        detail.update(found=True, chosen=j, parameters=pairs[j], goal_step=int(goal[:, j].argmax()),
            static_margin=float(static[:, j].min()), reintegration_error=error)
        if j != original_j:
            detail.update(short_low_margin_substitution=True,
                original_chosen=original_j, original_parameters=pairs[original_j],
                original_static_margin=float(static[:, original_j].min()))
        if speed_reserve:
            k = reserve_ids[j]
            detail['lower_speed_reserve_available'] = k is not None
            if k is not None:
                detail.update(lower_speed_reserve_parameters=pairs[k],
                    lower_speed_reserve_goal_step=int(goal[:, k].argmax()),
                    task_time_reserve_intervals=remaining - int(goal[:, k].argmax()),
                    reserve_is_static_task_witness=True, reserve_is_dynamic_certificate=False)
        plan.completion_witness = detail.copy()
    detail['compute_ms'] = 1000 * (perf_counter() - began)
    detail['stopping_backup_required'] = stopping_backup
    detail['lower_speed_reserve_required'] = speed_reserve and not allow_unreserved
    return plan, detail
