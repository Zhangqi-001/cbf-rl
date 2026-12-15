"""Continuous lateral task references anchored to the actual received pose."""
import numpy as np


def deform(reference, state, amplitude, length):
    reference, state = np.asarray(reference), np.asarray(state)
    assert length > 0. and np.isfinite([amplitude, length]).all()
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    nearest = int((np.linalg.norm(reference[:, :2] - state[:2], axis=1) +
        .25 * (1. - np.cos(reference[:, 2] - state[2]))).argmin())
    tangent = np.array([np.cos(reference[nearest, 2]), np.sin(reference[nearest, 2])])
    start = float(np.clip(arc[nearest] + (state[:2] - reference[nearest, :2]) @ tangent,
        0., arc[-1] - 1e-6))
    distance = np.linspace(0., arc[-1] - start, max(3, int(np.ceil((arc[-1] - start) / .12)) + 1))
    at = start + distance
    xy = np.column_stack([np.interp(at, arc, reference[:, k]) for k in range(2)])
    heading = np.interp(at, arc, np.unwrap(reference[:, 2]))
    normal = np.column_stack([-np.sin(heading), np.cos(heading)])
    initial_offset = float((state[:2] - xy[0]) @ normal[0])
    phase = np.clip(distance / min(length, distance[-1]), 0., 1.)
    offset = initial_offset * (1. - phase) + amplitude * np.sin(np.pi * phase)
    xy += offset[:, None] * normal
    xy[0], xy[-1] = state[:2], reference[-1, :2]
    direction = np.gradient(xy, axis=0)
    yaw = np.arctan2(direction[:, 1], direction[:, 0])
    yaw[0] = state[2]
    speed = np.interp(at, arc, reference[:, 3])
    result = np.column_stack([xy, yaw, speed])
    assert np.isfinite(result).all()
    return result
