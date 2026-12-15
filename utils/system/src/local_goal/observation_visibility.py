"""Conservative potential visibility of an uncertain target-center disk."""
import numpy as np


def potentially_visible(map_, origin, centers, radius, limit):
    """Exclude a disk only when one segment shadow contains the whole disk.

    The convex finite shadow is a subset of the actual occlusion shadow, so
    this can keep unnecessary branches but cannot exclude a visible disk.
    Half-space offsets include an outward numerical tolerance.
    """
    origin, centers = np.asarray(origin), np.atleast_2d(centers)
    possible = np.linalg.norm(centers-origin, axis=1) <= limit+radius+1e-7
    far = 4*np.linalg.norm(map_.world)
    va, vb = map_.a-origin, map_.b-origin
    aa = map_.a+far*va/np.maximum(np.linalg.norm(va, axis=1)[:, None], 1e-9)
    bb = map_.b+far*vb/np.maximum(np.linalg.norm(vb, axis=1)[:, None], 1e-9)
    polygons = np.stack([map_.a, map_.b, bb, aa], axis=1)
    edges = np.roll(polygons, -1, axis=1)-polygons
    turns = edges[:, :, 0]*np.roll(edges, -1, axis=1)[:, :, 1]-edges[:, :, 1]*np.roll(edges, -1, axis=1)[:, :, 0]
    convex = np.all(turns >= -1e-10, axis=1) | np.all(turns <= 1e-10, axis=1)
    delta = centers[:, None, None, :]-polygons[None]
    cross = edges[None, :, :, 0]*delta[:, :, :, 1]-edges[None, :, :, 1]*delta[:, :, :, 0]
    floor = radius*np.linalg.norm(edges, axis=2)+1e-7
    inside = np.all(cross >= floor[None], axis=2) | np.all(cross <= -floor[None], axis=2)
    fully_occluded = (inside & convex[None]).any(axis=1)
    return possible & ~fully_occluded
