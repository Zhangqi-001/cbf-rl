"""Form a visible approach along the opposite wall of a recess corridor."""

import numpy as np

from .portal_approach import PortalApproachFilter
from .portal_recovery import Portal


class RecessApproachFilter(PortalApproachFilter):
    """Use the known corridor and initial legal support to select an approach side."""

    def find_recess(self, state, mapping, belief):
        delta = self.goal - state[:2]
        length = np.linalg.norm(delta)
        points = belief.future(0.)
        if length <= self.radius or not len(points):
            return None
        forward = delta / length
        normal = np.array([-forward[1], forward[0]])
        side = np.sign((np.mean(points, axis=0) - state[:2]) @ normal)
        if side == 0.:
            return None
        normal = normal * side
        x0, y0 = state[:2] @ forward, state[:2] @ normal
        xgoal = self.goal @ forward
        outer = []
        before = []
        after = []
        for polygon in mapping.polygons:
            x, y = polygon @ forward, polygon @ normal
            if y.max() < y0 and x.min() <= x0 and x.max() >= xgoal:
                outer.append(y.max())
            if y.min() > y0:
                if x.min() <= x0 < x.max() < xgoal:
                    before.append((y.min(), x.max()))
                if x0 < x.min() < xgoal <= x.max():
                    after.append((y.min(), x.min()))
        if not outer or not before or not after:
            return None
        inner, recess = min(before)
        if not any(start > recess and abs(face - inner) < 1e-8 for face, start in after):
            return None
        pad = self.radius + self.cfg["safety_margin"] + .5 * self.cfg["vmax"] * self.cfg["dt"]
        lo, hi = max(outer) + pad, inner - pad
        if hi <= lo:
            return None
        alignment_length = 2. / self.cfg["kmax"]
        readiness = min(x0 + alignment_length, recess)
        return Portal(forward, normal, float(readiness), float(recess), np.linspace(lo, hi, 5))

    def prepare_view(self, state, previous, belief, mapping):
        if not hasattr(self, "portal"):
            self.portal = self.find_recess(state, mapping, belief)
        return super().prepare_view(state, previous, belief, mapping)
