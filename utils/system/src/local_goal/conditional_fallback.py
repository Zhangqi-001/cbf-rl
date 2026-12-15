"""Lawful temporal inputs at the unchanged, reviewed fallback dispatch hook.

Stationary exposure is a hypothetical feature, not a predicted controller or
safety test. All actual dispatch and remainder checks are inherited unchanged.
"""
from time import perf_counter

import numpy as np

from .final_fallback_release import FinalFallbackReleaseEnv
from .intervention import context
from .remainder_release import HORIZONS


LAGS = (5, 10, 20)
SAMPLES = (0, 4, 8, 12, 20, 30, 46)
STATE_DIM = 96 + len(LAGS) * 97
ACTION_DIM = 25 + 2 * len(SAMPLES) * 3


def temporal_features(env, x, d, selected, timing):
    """Read only past lawful contexts, own plans and current occupancy support."""
    histories = dict(env.lawful_history)
    temporal = []
    for lag in LAGS:
        value = histories.get(env.tick-lag)
        temporal.extend(np.zeros(96) if value is None else value)
        temporal.append(float(value is not None))
    xx = np.r_[x, temporal].astype(np.float32)
    check, remaining, inputs = env.original_backup.verify(
        env.safety, env.ego, env.current, env.belief)
    assert check['valid']
    source = env._pending_before_decide if timing['planner_accepted'] else env._fresh_feedback
    original = np.concatenate([env.ego[None], np.asarray(source['path'])])
    assert np.array_equal(selected['control'], source['control'])
    # Use exactly the original support propagation and geometric enclosures.
    # Repeat a terminal point only for computing a separately named dwell feature.
    horizon = max(SAMPLES)+1
    base = np.asarray([original[min(i, len(original)-1)] for i in range(horizon)])
    tail = np.asarray([remaining[min(i, len(remaining)-1)] for i in range(horizon)])
    proposals = []
    for choice, budget in enumerate(HORIZONS):
        hold = len(inputs)-1 if budget < 0 else min(budget, len(inputs)-1)
        path = base.copy() if choice == 0 else tail.copy()
        dwell = path.copy()
        dwell[hold+1:] = path[min(hold+1, len(path)-1)]
        dwell[hold+1:, 3] = 0.
        proposals.extend([path, dwell])
    paths = np.stack(proposals, axis=1)
    margins = env.safety.adjusted(paths, env.belief.tick)
    rows = []
    for choice in range(len(HORIZONS)):
        a, b = 2*choice, 2*choice+1
        exposure = np.clip(margins[list(SAMPLES), a]/4., -1., 1.).ravel()
        dwell = np.clip(margins[list(SAMPLES), b]/4., -1., 1.).ravel()
        valid = np.array([float(t < (len(original) if choice == 0 else len(remaining)))
            for t in SAMPLES])
        hold = len(inputs)-1 if HORIZONS[choice] < 0 else min(HORIZONS[choice], len(inputs)-1)
        executed = np.array([float(t <= hold+1) for t in SAMPLES])
        rows.append(np.r_[d[choice], exposure, dwell, valid, executed])
    dd = np.asarray(rows, np.float32)
    assert xx.shape == (STATE_DIM,) and dd.shape == (5, ACTION_DIM)
    assert np.isfinite(xx).all() and np.isfinite(dd).all()
    return xx, dd


class ConditionalFallbackEnv(FinalFallbackReleaseEnv):
    conditional_selector = None

    def reset(self, **kwargs):
        self.lawful_history = []
        self.conditional_event = None
        # A bound method must be obtained on each cloned env, not deep-copied.
        self.release_value_selector = None
        return super().reset(**kwargs)

    def before_final_schedule(self, selected, origin, timing, executor_ok):
        self.lawful_history.append((self.tick, context(self).copy()))
        self.lawful_history = self.lawful_history[-(max(LAGS)+1):]

        def choose(x, descriptors):
            began = perf_counter()
            xx, dd = temporal_features(self, x, descriptors, selected, timing)
            feature_ms = 1000*(perf_counter()-began)
            inference = perf_counter()
            choice = self.forced_choice if self.conditional_selector is None else int(
                self.conditional_selector(xx, dd))
            self.conditional_event = dict(tick=self.tick, x=xx.tolist(), descriptors=dd.tolist(),
                feature_ms=feature_ms, inference_ms=1000*(perf_counter()-inference),
                online_hidden_truth_used=False, choice=int(choice),
                hypothetical_dwell_is_not_a_safety_check=True)
            return choice

        self.release_value_selector = choose
        try:
            return super().before_final_schedule(selected, origin, timing, executor_ok)
        finally:
            self.release_value_selector = None

