"""Vectorized form of the original exact bounded-speed arc integration."""
import numpy as np


def move_batch(state, action, dt, vmax):
    state, action = np.asarray(state), np.asarray(action)
    x, y, theta, v = np.moveaxis(state, -1, 0)
    a, k = np.moveaxis(action, -1, 0)
    active = np.broadcast_to(dt, np.broadcast_shapes(v.shape, a.shape, np.shape(dt))).copy()
    stop = np.divide(v, -a, out=np.full_like(active, np.inf), where=a < -1e-15)
    top = np.divide(vmax-v, a, out=np.full_like(active, np.inf), where=a > 1e-15)
    active = np.maximum(0., np.minimum(active, np.minimum(stop, top)))
    vn = np.clip(v+a*active, 0, vmax)
    distance = v*active+.5*a*active**2+vn*(dt-active)
    angle = theta+k*distance
    dx = np.divide(np.sin(angle)-np.sin(theta), k, out=np.zeros_like(angle), where=np.abs(k)>1e-9)
    dy = np.divide(np.cos(theta)-np.cos(angle), k, out=np.zeros_like(angle), where=np.abs(k)>1e-9)
    dx = np.where(np.abs(k)<=1e-9, distance*np.cos(theta), dx)
    dy = np.where(np.abs(k)<=1e-9, distance*np.sin(theta), dy)
    return np.stack([x+dx, y+dy, (angle+np.pi)%(2*np.pi)-np.pi, np.broadcast_to(vn, angle.shape)], axis=-1)


def rectangle_circle_gaps(states, centers, radius, length, width):
    relative = np.asarray(centers)-states[..., :2]
    c, s = np.cos(states[..., 2]), np.sin(states[..., 2])
    longitudinal = relative[..., 0]*c+relative[..., 1]*s
    lateral = -relative[..., 0]*s+relative[..., 1]*c
    outside = np.maximum(np.abs(np.stack([longitudinal, lateral], axis=-1))-[length/2,width/2], 0.)
    return np.linalg.norm(outside, axis=-1)-radius


def static_separation_lower(map_, state, length, width):
    """Separating-axis lower bound on rectangle to polygon/world distance."""
    p, th = state[:2], state[2]
    e=np.array([np.cos(th),np.sin(th)]); f=np.array([-e[1],e[0]])
    hl, hw=length/2,width/2
    extent=hl*np.abs(e)+hw*np.abs(f)
    result=float(np.min(np.r_[p-extent,map_.world-p-extent]))
    for poly,(axes,lo,hi) in zip(map_.polygons,map_.axes):
        projection=p@axes.T; rr=hl*np.abs(axes@e)+hw*np.abs(axes@f)
        gap=np.maximum(lo-projection-rr,projection-rr-hi)
        loc=(poly-p)@np.stack([e,f],axis=1)
        boxgap=np.r_[loc.min(axis=0)-[hl,hw],-np.array([hl,hw])-loc.max(axis=0)]
        result=min(result,float(np.max(np.r_[gap,boxgap])))
    return result
