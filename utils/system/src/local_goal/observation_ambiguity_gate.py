"""Empirical motion-ambiguity fallback, not a contingent safety certificate."""
from time import perf_counter

import numpy as np

from src.local_goal.detection_feedback import choose as original_choose
from src.local_goal.detection_brake_gate import choose as full_or_brake


def choose(view):
    began = perf_counter()
    result = original_choose(view)
    ids = view.belief.active
    positions = view.graph.positions(ids, view.belief.phase())
    velocities = (view.graph.ends[ids]-view.graph.starts[ids])/(view.cfg['target_period_steps']*view.cfg['dt'])
    hypotheses = np.unique(np.round(np.c_[positions, velocities], 8), axis=0)
    uncertain = len(hypotheses) > 1
    gated = bool(uncertain and not result['finite'])
    if gated:
        result = full_or_brake(view)
    result.update(motion_hypotheses=int(len(hypotheses)),
        ambiguity_gate_used=gated, graph_motion_resolved=not uncertain,
        selection_rule='Keep complete finite choices; brake during unresolved current graph motion; otherwise original full/prefix/best-effort feedback.',
        compute_ms=1000*(perf_counter()-began))
    return result
