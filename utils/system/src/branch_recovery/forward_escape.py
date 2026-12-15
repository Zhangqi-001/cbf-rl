"""Keep a usable static exit when ranking the original checked maneuvers."""

import numpy as np

from .grounded_env import GroundedManeuverFilter


class ForwardEscapeFilter(GroundedManeuverFilter):
    def __init__(self, *args):
        super().__init__(*args)
        self.escape_switches = 0
        self.escape_input_changes = 0
        self.escape = None

    def has_forward_exit(self, states):
        # Each arc can start at rest after presetting curvature. This only
        # screens geometry; it grants no authority to the restart itself.
        length = self.cfg["vehicle_length"]
        arc = np.linspace(0., length, 15)[:, None, None]
        curvature = (self.cfg["kmax"] * np.array([-1., -.5, 0., .5, 1.]))[None, None, :]
        x, y, yaw = (v[None, :, None] for v in states.T[:3])
        angle = yaw + arc * curvature
        turning = curvature != 0.
        scale = np.where(turning, curvature, 1.)
        dx = np.where(turning, (np.sin(angle) - np.sin(yaw)) / scale, arc * np.cos(yaw))
        dy = np.where(turning, (np.cos(yaw) - np.cos(angle)) / scale, arc * np.sin(yaw))
        margins = self.static_margin(np.stack((x + dx, y + dy), axis=-1))
        margins = margins.reshape(len(arc), len(states), -1)
        return (margins.min(axis=0) >= length / (2 * (len(arc) - 1))).any(axis=-1)

    def select(self, pack, nominal):
        original, reason = super().select(pack, nominal)
        self.escape = None
        if reason != "finite_only":
            return original, reason
        terminal = pack["path"][-1]
        if self.has_forward_exit(terminal[[original]])[0]:
            return original, reason
        original_path = pack["path"][:, original, :2]
        if np.any(np.linalg.norm(original_path - self.goal, axis=1) < self.cfg["goal_radius"]):
            return original, reason
        candidates = np.flatnonzero(pack["valid"] & pack["static_valid"] & pack["moving"]
                                    & (pack["margin"] >= 0.) & np.isfinite(pack["route"])
                                    & (terminal[:, 3] == 0.))
        exits = candidates[self.has_forward_exit(terminal[candidates])] if len(candidates) else candidates
        if not len(exits):
            return original, reason
        eligible = np.zeros_like(pack["valid"])
        eligible[exits] = True
        selected, label = super().select(dict(pack, valid=eligible), nominal)
        if not eligible[selected] or label != "finite_only":
            raise AssertionError("a static exit does not replace the full finite check")
        changed = bool(np.max(np.abs(pack["controls"][0, original]
                                     - pack["controls"][0, selected])) > 1.e-6)
        self.escape_switches += 1
        self.escape_input_changes += int(changed)
        self.escape = dict(original_plan=original, exit_plan=selected, input_changed=changed)
        return selected, label
