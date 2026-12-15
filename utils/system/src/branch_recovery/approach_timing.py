"""Vary the pace of the current checked route after a legal reading."""

import numpy as np

from src.stage2b.motion import move_batch

from .approach_learning import ApproachFilter
from .corridor_pace import CorridorPaceFilter
from .execution_recovery import ExecutionRecoveryFilter


class RetimeApproachFilter(ApproachFilter):
    """Preserve the original path reference and the original check priority."""

    def rollouts(self, state, previous, unused=None):
        return CorridorPaceFilter.rollouts(self, state, previous, unused)

    def retimed(self, reference, controls, previous, pulse_scale):
        cfg = self.cfg
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1))]
        distance, begin = np.unique(arc[:-1], return_index=True)
        samples = controls[begin]
        steps = len(controls)
        states, inputs = np.empty_like(reference), np.empty_like(controls)
        states[0] = reference[0]
        last, traveled = previous, 0.
        pulse = cfg["target_period_steps"] // 2
        bias = pulse_scale * cfg["dt"] * cfg["a_rate"]
        for step in range(steps):
            a, k = (np.interp(traveled, distance, samples[:, j]) for j in range(2))
            desired = [a + (bias if step < pulse else 0.), k]
            if step >= self.brake_tick or traveled > arc[-1]:
                desired[0] = cfg["amin"]
            inputs[step] = command = np.clip(desired, *self.bounds(last))
            if step == 0 and abs(command[0] - controls[0, 0]) < 1.e-8:
                return None
            states[step + 1] = move_batch(states[step], command, cfg["dt"], cfg["vmax"])
            traveled += np.linalg.norm(states[step + 1, :2] - states[step, :2])
            last = command
        return states, inputs

    def select(self, pack, nominal):
        if self.motion is None:
            return super().select(pack, nominal)
        original, tier = CorridorPaceFilter.select(self, pack, self.approach_backup)
        if tier not in {"invariant", "finite_only"}:
            return original, tier
        reference = pack["path"][:, original]
        if np.linalg.norm(reference[-1, :2] - reference[0, :2]) < .15:
            return original, tier
        _, previous = self.application
        _, request = self.motion
        alternative = self.retimed(reference, pack["controls"][:, original], previous, request[1])
        if alternative is None:
            return original, tier
        path, inputs = alternative
        valid, _, _, margins = ExecutionRecoveryFilter.inspect(
            self, path[:, None], inputs[:, None], self.legal_support.tick)
        if not valid[0]:
            return original, tier
        terminal, _ = self.terminal_margin(path[-1:, :2])
        invariant = terminal[0] >= 0.
        if tier == "invariant" and not invariant:
            return original, tier
        index = ExecutionRecoveryFilter.append_choice(
            self, pack, path, inputs, margins[:, 0], float(terminal[0]), invariant, previous)
        return index, "invariant" if invariant else "finite_only"
