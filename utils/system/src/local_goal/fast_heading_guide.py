"""Batch the identical 27-neighbor heading-guide query without Python loops."""
from itertools import product

import numpy as np

from .heading_task_guide import HeadingTaskGuide


_original = HeadingTaskGuide.query
_offsets = np.asarray(list(product([-1, 0, 1], repeat=3)), dtype=int)


def query(self, poses):
    poses = np.asarray(poses)
    r, nt = self.resolution, self.shape[2]
    ix = np.rint(poses[:, 0] / r).astype(int)
    iy = np.rint(poses[:, 1] / r).astype(int)
    it = np.rint((poses[:, 2] + np.pi) * nt / (2 * np.pi)).astype(int) % nt
    x = ix[:, None] + _offsets[None, :, 0]
    y = iy[:, None] + _offsets[None, :, 1]
    t = (it[:, None] + _offsets[None, :, 2]) % nt
    valid = (x >= 0) & (x < self.shape[0]) & (y >= 0) & (y < self.shape[1])
    theta = t * 2 * np.pi / nt - np.pi
    angle = np.abs((theta - poses[:, None, 2] + np.pi) % (2 * np.pi) - np.pi)
    connection = np.hypot(x * r - poses[:, None, 0], y * r - poses[:, None, 1]) + self.radius * angle
    value = self.values[np.clip(x, 0, self.shape[0] - 1), np.clip(y, 0, self.shape[1] - 1), t] + connection
    return np.where(valid, value, np.inf).min(1)


def install():
    HeadingTaskGuide.query = query


def uninstall():
    HeadingTaskGuide.query = _original
