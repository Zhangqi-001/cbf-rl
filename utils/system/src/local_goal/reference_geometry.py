"""Lawful forecasts for both a candidate and the current dispatch proposal.

The original proposal is a forecast, not the future closed-loop no-op trace.
All distances use the existing safety filter and its current belief. This
module never receives an evaluator target or a realized future trajectory.
"""
import copy
from time import perf_counter

import numpy as np

from .decision_consequence import LawfulDecisionView
from .contract_recourse import state_features
from src.stage3e.execution import prediction


def dispatch_forecast(state, current, selected, pending, planner_accepted, cfg):
    """Capture exactly the currently selected source, including nonfinite ones."""
    source = pending if planner_accepted else selected
    available = source is not None and 'path' in source and 'controls' in source
    metadata = dict(available=available, selected_finite=bool(selected['finite']),
        selected_immediate=bool(selected['immediate_valid']), scope=selected['scope'],
        selected_control=np.asarray(selected['control']).tolist(),
        planner_accepted=bool(planner_accepted), actual_future_path=False)
    if not available:
        return None, None, metadata
    assert np.array_equal(source['control'], selected['control'])
    controls = np.concatenate([current[None], np.asarray(source['controls'])])
    path = np.concatenate([state[None], np.asarray(source['path'])])
    assert len(path) == len(controls)+1
    recomputed = prediction(state, controls, cfg)
    error = np.abs(path-recomputed)
    error[:, 2] = np.abs((path[:, 2]-recomputed[:, 2]+np.pi) % (2*np.pi)-np.pi)
    metadata.update(kinematic_maximum_error=float(error.max()), intervals=len(controls),
        committed_input_error=float(np.abs(controls[0]-current).max()),
        selected_input_error=float(np.abs(controls[1]-selected['control']).max()))
    assert metadata['kinematic_maximum_error'] <= cfg['stage3e_state_tolerance']
    assert metadata['committed_input_error'] == metadata['selected_input_error'] == 0.
    return path, controls, metadata


def lawful_geometry(env, selected, timing, bank):
    """Full existing margins, without mutating the executor's safety instance."""
    began = perf_counter()
    view = LawfulDecisionView(env)
    x = state_features(view)
    path, controls, info = dispatch_forecast(view.ego, view.current, selected,
        env._pending_before_decide, timing['planner_accepted'], view.cfg)
    safety = copy.deepcopy(view.safety, {id(view.safety.map): view.safety.map,
        id(view.navigator): view.navigator})
    candidate = np.asarray(bank['whole'])
    margins = safety.adjusted(candidate, view.belief.tick)
    info.update(candidate_forecast_ms=1000*(perf_counter()-began),
        online_hidden_truth_used=False, realized_future_features=False,
        persistent_certificate=False, baseline_is_current_proposal=True)
    arrays = dict(x=x, candidate_margins=margins, ego=view.ego.copy(),
        committed_input=view.current.copy(), active_support=view.belief.active.copy())
    if path is not None:
        arrays.update(reference_path=path, reference_controls=controls,
            reference_margins=safety.adjusted(path[:, None], view.belief.tick)[:, 0])
    info['total_feature_ms'] = 1000*(perf_counter()-began)
    return arrays, info
