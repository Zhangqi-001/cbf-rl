"""Rank checked first moves by a moving continuation at the next graph event."""
from collections import Counter

import numpy as np

from src.stage2b.motion import move_batch
from .observation_route import VisibilityConditionalFilter


class ExitContinuationFilter(VisibilityConditionalFilter):
    def __init__(self, *args):
        super().__init__(*args)
        self.exit_counts = Counter()

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        belief = self.legal_support
        if not len(belief.active) or not pack["valid"][original]:
            return original, label
        tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        candidates = np.flatnonzero(tier)
        if len(candidates) < 2:
            return original, label
        c = self.cfg
        lead = c["target_period_steps"] - belief.tick % c["target_period_steps"] + 2
        # Pick representatives by future state, including the current selection.
        # The observer can condition again one tick after the graph has switched.
        poses = pack["path"][lead, candidates]
        bins = np.round(poses / [.2,.2,.15,.25])
        _, distinct = np.unique(bins, axis=0, return_index=True)
        candidates = np.unique(np.r_[original,candidates[distinct]])
        if len(candidates) < 2:
            return original, label
        cuts = np.array([0, self.brake_tick, self.stop_tick -
                         int(np.ceil(c["vmax"] / (-c["amin"] * c["dt"]))) - 2])
        choices = np.repeat(candidates, len(cuts))
        end = np.tile(cuts, len(candidates))
        path = np.empty((self.steps+1, len(choices), 4))
        path[0] = pack["path"][lead, choices]
        previous = pack["controls"][lead-1, choices]
        rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
        for k in range(self.steps):
            pose = path[k]
            delta = self.goal - pose[:,:2]
            steer = 2 * np.sin(np.arctan2(delta[:,1],delta[:,0]) - pose[:,2])
            steer /= np.maximum(np.linalg.norm(delta,axis=1), .5)
            desired = np.c_[np.where(k < end,c["amax"],c["amin"]),steer]
            previous = np.clip(desired,np.maximum([c["amin"],-c["kmax"]],previous-rate),
                                np.minimum([c["amax"],c["kmax"]],previous+rate))
            path[k+1] = move_batch(pose,previous,c["dt"],c["vmax"])
        # Use every successor of today's support. A new sensor reading can
        # shrink this set. Hypothetical visibility never authorizes an input.
        margin = self.adjusted(path, belief.tick+lead).min(axis=(0,2))
        rest = (path[self.stop_tick:,:,3]==0.).all(axis=0) & (previous[:,0]<=0)
        goal_distance = np.linalg.norm(path[-1,:,:2]-self.goal,axis=1)
        moving = np.linalg.norm(path[0,:,:2]-self.goal,axis=1)-goal_distance > c["goal_radius"]
        valid = rest & moving & (margin>=0.)
        self.exit_counts["examined"] += 1
        if not valid.any():
            return original,label
        self.exit_counts["with_forward_continuation"] += 1
        if valid[choices==original].any():
            return original,label
        chosen = int(choices[np.argmin(np.where(valid,goal_distance,np.inf))])
        self.exit_counts["switches"] += 1
        self.exit_counts["different_first_input"] += int(
            abs(pack["controls"][0,chosen]-pack["controls"][0,original]).max()>1e-8)
        return chosen, "invariant" if pack["invariant_valid"][chosen] else "finite_only"
