"""One targeted diagnostic: require a full finite window before accelerating.

When no complete branch is available, use the original rate-limited braking
law. Its original finite/prefix/best-effort status is still reported. This is
an empirical recovery policy, not a proof of permanent safe stopping.
"""
from time import perf_counter

import numpy as np

from src.local_goal.detection_feedback import choose as original_choose
from src.local_goal.window_chain import bank, NAMES
from src.stage3e.execution import prediction


def choose(view):
    began = perf_counter()
    result = original_choose(view)
    result['brake_gate_used'] = not result['finite']
    if result['finite']:
        result['compute_ms'] = 1000*(perf_counter()-began)
        return result
    safety, c = view.safety, view.cfg
    lead = prediction(view.ego, [view.current], c)[-1]
    p, u = bank(safety, lead[None], view.current[None])
    index = NAMES.index('brake')
    p, u = p[:, 0, index], u[:, 0, index]
    whole = np.concatenate([view.ego[None], p])
    margins = safety.adjusted(whole[:, None], view.belief.tick)[:, 0]
    full, immediate, static = float(margins.min()), float(margins[:9].min()), float(margins[:, 0].min())
    rest = p[-1, 3] == 0. and u[-1, 0] <= 0.
    assert abs(full-result['all_full_margins'][index]) < 1e-10
    prefix = bool(rest and static >= -1e-6 and immediate >= 0.)
    result.update(control=u[0].copy(), selected=index, family='brake',
        scope='finite_prefix_only' if prefix else 'best_effort_no_valid_backup',
        finite=False, immediate_valid=prefix, full=full, immediate=immediate, static=static,
        committed_interval_margin=float(margins[:2].min()),
        compute_ms=1000*(perf_counter()-began))
    return result
