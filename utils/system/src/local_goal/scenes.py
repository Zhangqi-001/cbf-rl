"""Additional polygon geometry, used only in explicitly declared local ranges."""
import hashlib
import numpy as np
from scipy.spatial import ConvexHull
from src.unstructured_v1.geometry import scene as original_scene


def scene(family,seed):
    polygons,start,goal,spawn=original_scene(family,seed)
    if not (22_000_000<=seed<23_000_000 or 32_000_000<=seed<33_000_000):
        return polygons,start,goal,spawn
    rng=np.random.default_rng(seed+771003);result=[]
    for polygon in polygons:
        center=polygon.mean(0);theta=rng.uniform(-.12,.12)
        rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        points=(polygon-center)*rng.uniform(.92,1.08,(1,2))
        points=points@rotation.T+center+rng.uniform(-.16,.16,2)
        result.append(points[ConvexHull(points).vertices])
    for _ in range(int(rng.integers(1,4))):
        center=np.array([rng.uniform(5,18),rng.choice([rng.uniform(1.8,3.4),rng.uniform(12.5,14.2)])])
        theta=np.sort(rng.uniform(0,2*np.pi,6));radius=rng.uniform(.3,.65,6)
        points=center+np.c_[np.cos(theta),np.sin(theta)]*radius[:,None]
        result.append(points[ConvexHull(points).vertices])
    return result,start,goal,spawn


def geometry_sha(family,seed):
    polygons,start,goal,spawn=scene(family,seed)
    return hashlib.sha256(b''.join(np.asarray(p,dtype='<f8').tobytes() for p in [*polygons,start,goal,spawn])).hexdigest()


def install():
    # Both the observed plant and its existing DirectPlanner must construct the
    # same static map. Historical seeds delegate exactly to the original code.
    import src.stage3a.env
    src.stage3a.env.scene=scene
