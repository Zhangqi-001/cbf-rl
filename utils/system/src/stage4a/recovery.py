"""Soft action-consequence feedback. No invariant or recursive-safety certificate.

Only current support, queued commands and model propagation are inputs.
The original seven-branch feedback implementation is reused unchanged.
"""
from time import perf_counter
import numpy as np
from src.stage3e.execution import feedback, propagated


def assess(safety, path, controls, belief, cfg):
    start = perf_counter()
    j = min(cfg['recovery_lookahead_ticks'], len(controls)-1)
    future = propagated(belief, belief.tick+j)
    captured = {}
    original = safety.adjusted

    def capture(paths, origin):
        margins = original(paths, origin)
        captured.update(paths=paths, margins=margins)
        return margins

    safety.adjusted = capture
    try:
        result = feedback(safety, np.asarray(path)[j], np.asarray(controls)[j-1], future)
    finally:
        safety.adjusted = original
    paths, margins = captured['paths'], captured['margins']
    minimum = margins.min(axis=(0,2))
    stopped = paths[-1,:,3] == 0.
    full = (minimum >= -1e-6) & stopped
    short = (margins[:,:,0].min(axis=0) >= -1e-6) & (margins[:9].min(axis=(0,2)) >= 0.) & stopped
    moving = np.linalg.norm(paths[13,:,:2]-paths[1,:,:2],axis=1) > .15
    direction = (paths[13,:,2]-paths[1,:,2]+np.pi)%(2*np.pi)-np.pi
    available = short & moving
    directions = sum(bool(np.any(available & mask)) for mask in [direction < -.12, abs(direction) <= .12, direction > .12])
    bad = margins.min(axis=2) < -1e-6
    prefix = np.where(bad.any(axis=0), bad.argmax(axis=0), len(margins))
    prefix_s = np.maximum(0., prefix-1)*cfg['dt']
    # Dimensionless [0,1] score. A stationary plan with no escape options
    # cannot earn the moving/directional component merely by reaching v=0.
    margin_score = float(np.clip(max(minimum)/cfg['recovery_margin_scale_m'],0.,1.))
    horizon = (len(margins)-1)*cfg['dt']
    quality = (.30*float(full.mean()) + .25*margin_score + .25*directions/3.
               + .20*float(np.clip(max(prefix_s)/horizon,0.,1.)))
    return dict(quality=float(quality), full_branches=int(full.sum()), short_branches=int(short.sum()),
        moving_branches=int(available.sum()), directions=int(directions),
        best_margin_m=float(max(minimum)), max_connection_s=float(max(prefix_s)),
        predicted_first_loss_s=float(min(prefix_s)), lookahead_s=j*cfg['dt'],
        prediction_origin_tick=int(belief.tick), probe_tick=int(future.tick),
        finite_only=True, certified=False, branch_scope=result['scope'],
        compute_ms=1000*(perf_counter()-start))
