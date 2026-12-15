"""Validate data before actuator arithmetic or CUDA indexing."""

import numpy as np


def finite(name, data, **context):
    invalid = ~np.isfinite(data)
    if np.any(invalid):
        raise FloatingPointError(f"{name}: {context}, invalid indices "
                                 f"{np.argwhere(invalid)[:8].tolist()}")


def integer(name, value, low, high):
    finite(name, value)
    if not low <= value <= high or value != int(value):
        raise ValueError(f"{name}={value!r}, expected integer in [{low}, {high}]")
    return int(value)


def option(action, modes):
    if np.shape(action) != (4,):
        raise ValueError(f"option shape {np.shape(action)}, expected (4,)")
    finite("option", action)
    integer("option mode", action[0], 0, modes - 1)
    if np.any(np.abs(action[1:]) > 1.):
        raise ValueError(f"option parameters out of range: {action}")


def history(data, cfg):
    if np.shape(data) != (cfg["history"], cfg["token_dim"]):
        raise ValueError(f"invalid history shape {np.shape(data)}")
    finite("history", data)
    if np.any(np.abs(data) > 1.):
        raise ValueError("history outside the normalized observation range")


def terminal(done, goal, contact, timeout):
    flags = (done, goal, contact, timeout)
    if any(flag not in (False, True) for flag in flags):
        raise ValueError(f"nonbinary termination flags: {flags}")
    if int(goal) + int(contact) + int(timeout) != int(done):
        raise ValueError(f"inconsistent termination flags: {flags}")
