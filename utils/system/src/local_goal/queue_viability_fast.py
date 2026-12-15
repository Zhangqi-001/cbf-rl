"""Accelerated proposals with independent exact final path reconstruction."""
from contextlib import contextmanager
import ctypes
from pathlib import Path
from time import perf_counter

import numpy as np

from . import queue_viability_search as reference
from src.stage3e.execution import prediction


LIBRARY = Path(__file__).with_name('_queue_viability.dll')
_lib = None


def library():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(LIBRARY.resolve()))
        vector = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        _lib.queue_rollout.argtypes = [ctypes.c_int]*3+[vector]*6
        _lib.queue_rollout.restype = None
    return _lib


def rollout(view, targets):
    n, k, _ = targets.shape
    h = view.safety.steps+1
    x, u = np.empty((h+1, n, 4)), np.empty((h, n, 2))
    c = np.asarray([view.cfg[z] for z in ['dt', 'vmax', 'amin', 'amax', 'kmax', 'a_rate', 'k_rate']])
    library().queue_rollout(h, n, k, np.ascontiguousarray(view.ego),
        np.ascontiguousarray(view.current), np.ascontiguousarray(targets), c, x, u)
    assert (x[-1, :, 3] == 0.).all() and (u[-1, :, 0] <= 0.).all()
    assert (abs(np.diff(u, axis=0))-
        np.asarray([view.cfg['a_rate'], view.cfg['k_rate']])*view.cfg['dt']).max() < 1e-8
    return x, u


def propose(view, settings=None):
    timings = dict(rollout_ms=0., assessment_ms=0., original_flow_ms=0.)
    old_rollout, old_assess, old_flow = reference.rollout, reference.assess, reference.flow_paths

    def measured(fn, key):
        def call(*args, **kwargs):
            began = perf_counter()
            result = fn(*args, **kwargs)
            timings[key] += 1000*(perf_counter()-began)
            return result
        return call

    reference.rollout = measured(rollout, 'rollout_ms')
    reference.assess = measured(old_assess, 'assessment_ms')
    reference.flow_paths = measured(old_flow, 'original_flow_ms')
    try:
        plan, detail = reference.propose(view, settings)
    finally:
        reference.rollout, reference.assess, reference.flow_paths = old_rollout, old_assess, old_flow
    detail['components_ms'] = timings
    if plan is not None:
        # Native code never supplies a safety certificate. Re-integrate every
        # selected command with the same executable Python plant formula.
        exact = prediction(view.ego, plan.controls, view.cfg)
        error = float(abs(exact-plan.path).max())
        detail['selected_reintegration_error'] = error
        assert error < 1e-8
        plan.path = exact
        check, _, _ = plan.verify(view.safety, view.ego, view.current, view.belief)
        detail['exact_final_check'] = check
        if not check['valid']:
            detail.update(proposed=False, rejection='exact_final_check')
            plan = None
    return plan, detail
