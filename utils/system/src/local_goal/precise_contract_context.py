"""Small source-time point sets retaining metric occupancy information."""
import numpy as np


OFFSETS = (0, 5, 10, 20, 35)
POINTS_PER_TIME = 16


def occupancy_context(env):
    env.safety.prepare(env.belief, env.map)
    result = np.zeros((len(OFFSETS), POINTS_PER_TIME, 3), np.float32)
    angle = env.ego[2]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for index, offset in enumerate(OFFSETS):
        tree = env.safety.occupancy.tree(env.tick + offset)
        if tree is None:
            continue
        # Duplicate positions at graph vertices carry no extra geometric
        # information. Rounding applies only to network input, never safety.
        points = np.unique(np.round(tree.data, 8), axis=0)
        delta = points - env.ego[:2]
        nearest = np.argsort(np.linalg.norm(delta, axis=1), kind='stable')[:POINTS_PER_TIME]
        n = len(nearest)
        result[index, :n, :2] = (delta[nearest] @ rotation) / 10.
        result[index, :n, 2] = 1.
    assert np.isfinite(result).all()
    return result
