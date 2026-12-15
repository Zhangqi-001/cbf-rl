"""Keep a renewable stop option up to the next useful observation boundary."""

from collections import Counter

import numpy as np

from src.stage2b.motion import move_batch
from .observation_route import VisibilityConditionalFilter


class RenewableApproachFilter(VisibilityConditionalFilter):
    def __init__(self, *args):
        super().__init__(*args)
        self.renewal_counts = Counter()
        self.recovery_event = None

    def corridor(self, start, mapping):
        """Find the center clearance of the initial through corridor."""
        direction = (self.goal - start[:2]) / np.linalg.norm(self.goal - start[:2])
        normal = np.array([-direction[1], direction[0]])
        offsets = np.arange(-3., 3.01, .1)
        d = self.radius + self.cfg["safety_margin"]
        # Check the upstream line at several positions, before branching.
        width = []
        for advance in (0., 1., 2.):
            xy = start[:2]+advance*direction+offsets[:,None]*normal
            free = np.asarray(mapping.clearance(xy)) >= d
            if not free[30]:
                return None
            left = np.flatnonzero(~free[:30])
            right = np.flatnonzero(~free[31:])
            width.append((right[0]+31 if len(right) else len(offsets)) -
                         (left[-1]+1 if len(left) else 0))
        if max(width)*.1 > 1.55:
            return None
        return direction, normal

    def prepare_view(self, state, previous, belief, map_):
        if not hasattr(self, "corridor_frame"):
            self.corridor_frame = self.corridor(state, map_)
        return super().prepare_view(state, previous, belief, map_)

    def preview(self, packed, indices, ready):
        """Check braking on every shifted interval until the next graph reading."""
        plans=packed["path"][:, indices]
        controls=packed["controls"][:, indices]
        stop=self.stop_tick
        span=self.steps
        # At each possible replan boundary use the identical suffix with
        # extra stationary samples and all current graph successors.
        shifted=np.minimum(np.arange(span+1)[:,None]+np.arange(1,ready+1),span)
        poses=plans[shifted]
        terminal=plans[-1,:,3]==0.
        stationary=(poses[stop:,:,:,3] == 0.).all(0).all(0) & terminal & (controls[-1,:,0] <= 0.)
        dynamic_radius=(self.radius+self.cfg["target_radius"]+self.cfg["initial_cell_radius"]
                        +self.cfg["safety_margin"]+ self.cfg["target_grid"]*np.sqrt(2)
                        /(2*self.cfg["target_period_steps"]))
        tick=self.legal_support.tick
        prefix_padding=poses[:,:,:,3].max(0)*self.cfg["dt"]/2
        # The suffix up to the original endpoint is part of a valid plan.
        # Only the appended stopped samples introduce new occupied space.
        rest=plans[-1,:,:2]
        margins=self.static_margin(rest)-prefix_padding.max(0)
        for k in range(1,ready+1):
            tree=self.occupancy.tree(tick+span+k)
            if tree is not None:
                margins=np.minimum(margins,tree.query(rest)[0]-dynamic_radius-prefix_padding[k-1])
        return stationary, margins

    def select(self, pack, nominal):
        index, label = super().select(pack, nominal)
        self.recovery_event = None
        belief = self.legal_support
        frame = self.corridor_frame
        if frame is None or not len(belief.active) or not pack["valid"][index]:
            return index, label
        if self.navigator.distance(pack["path"][0,index,:2])[0] < 2*self.cfg["vmax"]:
            return index, label
        candidates = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        indices = np.flatnonzero(candidates & (pack["margin"] >= 0))
        if len(indices) < 2 or not candidates[index]:
            return index, label
        period=self.cfg["target_period_steps"]
        ready=period-belief.tick%period+1
        poses=pack["path"][ready,indices]
        stationary, margin=self.preview(pack,indices,ready)
        original=np.flatnonzero(indices==index)
        if len(original) and stationary[original[0]] and margin[original[0]]>=0.:
            self.renewal_counts["original_renewable"]+=1
            return index,label
        legal=np.flatnonzero(stationary & (margin>=0.))
        if not len(legal):
            self.renewal_counts["all_fail"]+=1
            return index,label
        progress=(poses[legal,:2]-pack["path"][0,index,:2])@frame[0]
        # Prefer progressing while leaving a stop that survives the complete
        # next observation and committed-control period.
        chosen=indices[legal[int(np.argmax(progress))]]
        if np.allclose(pack["controls"][0,chosen],pack["controls"][0,index],atol=1e-8,rtol=0.):
            return index,label
        self.renewal_counts["selected"]+=1
        self.recovery_event=dict(selected=True, new_input=pack["controls"][0,chosen].tolist(),
                                 pending_reading_tick=belief.tick+ready,
                                 reserve_margin_m=float(margin[np.flatnonzero(indices==chosen)[0]]))
        return chosen,"invariant" if pack["invariant_valid"][chosen] else "finite_only"
