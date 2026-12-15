"""Causal summaries of the bank checked for the last dispatched input."""

import numpy as np


RECOURSE_FEATURES = 10


def summarize_recourse(pack, state, safety):
    cfg = safety.cfg
    moving = pack["moving"] & np.isfinite(pack["route"])
    confidence = np.zeros(RECOURSE_FEATURES, np.float32)
    confidence[0] = 1.
    direction = pack["direction"]
    invariant = pack["invariant_valid"]
    checked = invariant if invariant.any() else pack["valid"]
    start = safety.navigator.distance(state[:2])[0]
    reach = cfg["vmax"] * cfg["recovery_motion_horizon"]
    for offset, sector in zip((1, 4, 7),
                              (direction < -.12, np.abs(direction) <= .12, direction > .12),
                              strict=True):
        candidates = moving & sector
        legal = checked & candidates
        if candidates.any():
            confidence[offset] = legal.sum() / candidates.sum()
            confidence[offset + 1] = np.clip(pack["margin"][candidates].max(), -1., 1.)
        else:
            confidence[offset + 1] = -1.
        if legal.any() and np.isfinite(start):
            confidence[offset + 2] = np.clip((start - pack["route"][legal].min()) / reach, -1., 1.)
    return confidence


def lift_encoder(model, state, extra_features):
    """Insert zero columns before the event flag, preserving the old model."""
    key = "encoder.embed.0.weight"
    old = state[key]
    new = model.state_dict()[key]
    if old.shape == new.shape:
        model.load_state_dict(state)
        return
    if new.shape != (old.shape[0], old.shape[1] + extra_features):
        raise ValueError("incompatible initial encoder")
    lifted = new.new_zeros(new.shape)
    lifted[:, :old.shape[1] - 1] = old[:, :-1]
    lifted[:, -1] = old[:, -1]
    model.load_state_dict(dict(state, **{key: lifted}))
