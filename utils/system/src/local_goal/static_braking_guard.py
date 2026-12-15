"""Preserve an existing static-feasible brake in uncertified best-effort fallback."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .env import LocalEnv
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction, checked


def braking_branch(safety, state, current, belief):
    """The original seventh branch, including the irrevocable current interval."""
    cfg = safety.cfg
    lead = prediction(state, [current], cfg)
    path = np.empty((safety.steps+1, 4))
    path[0] = lead[-1]
    controls = np.empty((safety.steps, 2))
    previous = current.copy()
    rate = np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt']
    for i in range(safety.steps):
        controls[i] = np.clip([cfg['amin'], 0.],
            np.maximum([cfg['amin'], -cfg['kmax']], previous-rate),
            np.minimum([cfg['amax'], cfg['kmax']], previous+rate))
        path[i+1] = move_batch(path[i], controls[i], cfg['dt'], cfg['vmax'])
        previous = controls[i]
    whole = np.concatenate([state[None], path])
    detail = checked(safety, whole, controls, belief)
    return path, controls, detail


def protect(original, safety, state, current, belief):
    began = perf_counter()
    selected = original(safety, state, current, belief)
    status = dict(checked=False, changed=False, original_scope=selected['scope'],
        original_static=selected['static'], original_control=selected['control'].tolist(),
        finite_dynamic_certificate=False)
    if selected['scope'] == 'best_effort_no_valid_backup' and selected['static'] < -1e-6:
        path, controls, detail = braking_branch(safety, state, current, belief)
        status.update(checked=True, brake_static=detail['static'], brake_full=detail['full'],
            brake_immediate=detail['immediate'], brake_strict_rest=detail['strict_rest'],
            brake_control=controls[0].tolist())
        if detail['static'] >= -1e-6 and detail['strict_rest']:
            # The same original candidate was already evaluated in the failed
            # full and prefix bank; only the best-effort ordering changes.
            assert not detail['finite'] and not detail['immediate_valid']
            status['changed'] = True
            selected = dict(control=controls[0].copy(), controls=controls, path=path,
                scope='static_brake_best_effort_dynamic_unverified', finite=False,
                immediate_valid=False, static=detail['static'], full=detail['full'],
                immediate=detail['immediate'], chosen=6, branches=7)
    selected['compute_ms'] = 1000*(perf_counter()-began)
    return selected, status


class StaticBrakingGuardEnv(LocalEnv):
    @contextmanager
    def guard(self):
        import src.stage4a_verification.controlled_clock as clock
        original = clock.feedback
        self._static_guard_status = dict(checked=False, changed=False)

        def feedback(safety, state, current, belief):
            selected, status = protect(original, safety, state, current, belief)
            self._static_guard_status = status
            return selected

        clock.feedback = feedback
        try:
            yield
        finally:
            clock.feedback = original

    def decide(self, observation):
        began = perf_counter()
        with self.guard():
            control, timing = super().decide(observation)
        timing['static_braking_guard'] = dict(self._static_guard_status,
            scheduled_guard=bool(self._static_guard_status['changed'] and
                timing['continuation_scope'] == 'static_brake_best_effort_dynamic_unverified' and
                not timing['executor_deadline_miss']))
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control, timing
