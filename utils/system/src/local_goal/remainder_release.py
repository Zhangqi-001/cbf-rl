"""A bounded choice of when to release an actually selected original backup.

The choice changes only future, rechecked commands. It neither renews the
absolute expiry nor treats a remaining window as a new full certificate.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .intervention import context
from .original_backup_remainder import OriginalBackupRemainderEnv
from .static_braking_guard import StaticBrakingGuardEnv
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction


HORIZONS = (0, 1, 4, 12, -1)
DESCRIPTOR_DIM = 25


def choice_features(env, result, check, path, inputs):
    """Only observations, own queue and model-predicted backup states."""
    cfg = env.cfg
    distance = float(env.navigator.distance(env.ego[:2])[0])
    valid_distance = np.isfinite(distance)
    distance = distance if valid_distance else float(np.linalg.norm(env.goal-env.ego[:2]))
    rows = []
    th = env.ego[2]
    remaining = len(inputs)-1
    for candidate, horizon in enumerate(HORIZONS):
        hold = remaining if horizon < 0 else min(horizon, remaining)
        if candidate == 0:
            forecast = np.concatenate([env.ego[None], np.asarray(result['path'])])
            command = result['control']
            end = forecast[-1]
            point = forecast[min(1+12, len(forecast)-1)]
            margin = result['full']
            immediate = result['immediate']
            travel = np.linalg.norm(np.diff(forecast[:, :2], axis=0), axis=1).sum()
        else:
            end = path[min(1+hold, len(path)-1)]
            point = path[min(1+12, len(path)-1)]
            command = inputs[1]
            margin, immediate = check['full'], check['immediate']
            travel = np.linalg.norm(np.diff(path[:min(2+hold, len(path)), :2], axis=0), axis=1).sum()
        delta = end[:2]-env.ego[:2]
        route = float(env.navigator.distance(end[:2])[0])
        point_route = float(env.navigator.distance(point[:2])[0])
        finite_route = np.isfinite(route) and np.isfinite(point_route)
        route = route if np.isfinite(route) else np.linalg.norm(env.goal-end[:2])
        point_route = point_route if np.isfinite(point_route) else np.linalg.norm(env.goal-point[:2])
        descriptor = np.r_[np.eye(5)[candidate], hold/46., remaining/46.,
            (env.tick-env.original_backup.tick)/46., np.asarray(command)/SCALE,
            (np.asarray(command)-inputs[0])/SCALE,
            [np.cos(th)*delta[0]+np.sin(th)*delta[1],
             -np.sin(th)*delta[0]+np.cos(th)*delta[1]],
            np.sin(end[2]-th), np.cos(end[2]-th), end[3]/cfg['vmax'],
            (distance-route)/8., (distance-point_route)/8., travel/8.,
            margin/4., immediate/4., float(valid_distance), float(finite_route),
            float(env.belief.detected_ever)]
        assert descriptor.shape == (DESCRIPTOR_DIM,)
        assert np.isfinite(descriptor).all()
        rows.append(np.clip(descriptor, -1, 1))
    return context(env), np.asarray(rows, np.float32)


class RemainderReleaseEnv(OriginalBackupRemainderEnv):
    """One observable eligibility event; fixed release budget, full takeover allowed."""
    forced_choice = 0
    release_value_selector = None

    def reset(self, **kwargs):
        self.choice_event = None
        self.choice_until_tick = -1
        self.choice_index = 0
        return super().reset(**kwargs)

    @contextmanager
    def guard(self):
        import src.stage4a_verification.controlled_clock as clock
        with StaticBrakingGuardEnv.guard(self):
            old_feedback, old_checked = clock.feedback, clock.checked
            self._remainder_used = False
            self._remainder_status = dict(checked=False, used=False, scheduled=False,
                persistent_certified=False, fresh_full_horizon=False)

            def feedback(safety, state, current, belief):
                began = perf_counter()
                result = old_feedback(safety, state, current, belief)
                self._fresh_feedback = result
                self._remainder_status.update(original_feedback_finite=bool(result['finite']),
                    original_scope=result['scope'], original_control=result['control'].tolist())
                check, path, inputs = (dict(valid=False, reason='absent'), None, None)
                if not result['finite'] and self.original_backup is not None:
                    check, path, inputs = self.original_backup.verify(safety, state, current, belief)
                    self._remainder_status.update(checked=True, check=check)
                if check['valid'] and self.choice_event is None:
                    x, descriptors = choice_features(self, result, check, path, inputs)
                    choice = int(self.release_value_selector(x, descriptors)
                        if self.release_value_selector is not None else self.forced_choice)
                    assert 0 <= choice < len(HORIZONS)
                    horizon = HORIZONS[choice]
                    hold = len(inputs)-1 if horizon < 0 else min(horizon, len(inputs)-1)
                    self.choice_index = choice
                    self.choice_until_tick = self.tick+hold
                    self.choice_event = dict(tick=self.tick, choice=choice, hold_ticks=hold,
                        absolute_release_tick=self.choice_until_tick, original_end_tick=check['end_tick'],
                        detected_ever=bool(belief.detected_ever), x=x.tolist(),
                        descriptors=descriptors.tolist(), check=check,
                        current_input=current.tolist(), original_next=result['control'].tolist(),
                        remaining_next=inputs[1].tolist(), online_hidden_truth_used=False)
                if check['valid'] and self.tick < self.choice_until_tick:
                    self._remainder_used = True
                    self._remainder_status.update(used=True, remaining_window_valid=True,
                        next_control=inputs[1].tolist())
                    result = dict(control=inputs[1].copy(), controls=inputs[1:].copy(), path=path[1:].copy(),
                        scope='original_backup_remaining_absolute_window', finite=False,
                        immediate_valid=True, static=check['static'], full=check['full'],
                        immediate=check['immediate'], remaining_window_valid=True, fresh_full_horizon=False)
                result['compute_ms'] = 1000*(perf_counter()-began)
                return result

            def checked(safety, path, controls, belief):
                detail = old_checked(safety, path, controls, belief)
                if self._remainder_used and not detail['finite']:
                    detail.update(immediate_valid=False, prefix_blocked_by_valid_remainder=True)
                return detail

            clock.feedback, clock.checked = feedback, checked
            try:
                yield
            finally:
                clock.feedback, clock.checked = old_feedback, old_checked

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        timing['remainder_release_choice'] = dict(choice=self.choice_index,
            choice_tick=None if self.choice_event is None else self.choice_event['tick'],
            release_tick=self.choice_until_tick, single_observable_event=True)
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control, timing

