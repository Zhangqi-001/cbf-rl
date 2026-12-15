"""Extend a checked approach request through the first legal observation window."""

from .approach_learning import ApproachEnv


class ReadingApproachEnv(ApproachEnv):
    def approach_available(self, state):
        frame = self.approach_frame
        return (frame is not None and frame.conflict > 1.5 and len(self.belief.active) > 0
                and (state[:2] - frame.origin) @ frame.forward
                < frame.conflict + self.cfg["approach_end_offset"])
