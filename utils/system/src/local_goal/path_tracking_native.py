"""Native equivalent of path-following proposals; no native safety decision."""
import ctypes
from pathlib import Path

import numpy as np

_library = None


def rollout(view, reference, pairs):
    global _library
    if _library is None:
        _library = ctypes.CDLL(str(Path(__file__).with_name('_path_tracking.dll').resolve()))
        vector = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        _library.path_tracking.argtypes = [ctypes.c_int]*3+[vector]*9
        _library.path_tracking.restype = None
    reference = np.ascontiguousarray(reference, dtype=np.float64)
    pairs = np.ascontiguousarray(pairs, dtype=np.float64)
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    n, h = len(pairs), view.safety.steps + 1
    states, controls = np.empty((h+1, n, 4)), np.empty((h, n, 2))
    constants = np.asarray([view.cfg[k] for k in ['dt','vmax','amin','amax','kmax','a_rate','k_rate']])
    _library.path_tracking(h,n,len(reference),np.ascontiguousarray(view.ego),
        np.ascontiguousarray(view.current),reference,arc,pairs,
        np.ascontiguousarray(view.safety.goal, dtype=np.float64),constants,states,controls)
    assert np.isfinite(states).all() and np.isfinite(controls).all()
    assert (states[-1,:,3] == 0.).all() and (controls[-1,:,0] <= 0.).all()
    assert (abs(np.diff(controls,axis=0))-
        np.asarray([view.cfg['a_rate'],view.cfg['k_rate']])*view.cfg['dt']).max() < 1e-8
    return states, controls
