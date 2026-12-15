"""Isolated strict C arithmetic, never a safety decision or occupancy model."""
import ctypes
from pathlib import Path

import numpy as np


_library = None


def library():
    global _library
    if _library is None:
        _library = ctypes.CDLL(str(Path(__file__).with_name('_flow_arithmetic.dll').resolve()))
        vector = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        integer = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
        _library.flow_move.argtypes = [ctypes.c_int, vector, vector, ctypes.c_double, ctypes.c_double, vector]
        _library.flow_move.restype = None
        _library.flow_brake_counts.argtypes = [ctypes.c_int, vector, vector] + [ctypes.c_double] * 4 + [integer]
        _library.flow_brake_counts.restype = ctypes.c_int
    return _library


def move_batch(state, action, dt, vmax):
    state, action = np.asarray(state), np.asarray(action)
    shape = np.broadcast_shapes(state.shape[:-1], action.shape[:-1])
    x = np.ascontiguousarray(np.broadcast_to(state, shape + (4,)), dtype=np.float64)
    u = np.ascontiguousarray(np.broadcast_to(action, shape + (2,)), dtype=np.float64)
    result = np.empty(shape + (4,), np.float64)
    library().flow_move(int(np.prod(shape)) if shape else 1, x, u, float(dt), float(vmax), result)
    return result


def brake_steps(speed, acceleration, cfg):
    shape = np.broadcast_shapes(np.shape(speed), np.shape(acceleration))
    v = np.array(np.broadcast_to(speed, shape), dtype=np.float64, order='C', copy=True)
    a = np.array(np.broadcast_to(acceleration, shape), dtype=np.float64, order='C', copy=True)
    result = np.zeros(shape, np.int64)
    status = library().flow_brake_counts(v.size, v, a, cfg['dt'], cfg['vmax'], cfg['amin'], cfg['a_rate'], result)
    assert status == 0, 'Finite bounded braking failed to stop'
    return result
