"""Use a checked stationary launch while the first policy request is in flight."""

import numpy as np

from src.stage2b.motion import move_batch

from .corridor_pace import FALLBACK, Tail
from .eacr import EACREnv
from .safe_progress_exit import ExitReplayFilter, ExitWallFilter, assess


class ExitLaunchEnv(EACREnv):
    def solve_request(self, packet, option, state, nominal, previous, belief):
        # Read the real queue decision. The waiting packet is not a control.
        self.safety.first_request_in_flight = (
            self.tick == 0 and packet is None and bool(self.pending_requests))
        return super().solve_request(packet, option, state, nominal, previous, belief)


class CheckedExitLaunch:
    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if (self.exit_settings is None or self.island is None
                or not getattr(self, "first_request_in_flight", False)
                or tier not in ("invariant", "finite_only", FALLBACK)):
            return original, tier
        state, previous = self.application
        if state[3] != 0. or np.any(previous != 0.):
            return original, tier
        tick = self.legal_support.tick
        paths = np.broadcast_to(state, (self.steps + 1, 1, 4)).copy()
        commands = np.zeros((self.steps, 1, 2))
        name = "checked_launch_hold"
        if self.exit_settings.get("launch_keep_acceleration", False):
            # Separate launch timing from the first bend by keeping the
            # incumbent acceleration. A fresh straight stop backs the input.
            commands[0, 0, 0] = pack["controls"][0, original, 0]
            brake = [self.cfg["amin"], 0.]
            dt, vmax = self.cfg["dt"], self.cfg["vmax"]
            for i in range(self.steps):
                if i:
                    commands[i, 0] = np.clip(brake, *self.bounds(commands[i - 1, 0]))
                paths[i + 1, 0] = move_batch(paths[i, 0], commands[i, 0], dt, vmax)
                if paths[i + 1, 0, 3] == 0. and commands[i, 0, 0] <= 0.:
                    paths[i + 2:, 0] = paths[i + 1, 0]
                    commands[i + 1:, 0] = commands[i, 0]
                    break
            name = "checked_launch_straight"
        full, _, adjusted, spans, floor, terminal, valid = assess(
            self, pack, original, tier, paths, commands, tick)
        if not full[0] or not valid[0]:
            return original, tier
        tail = Tail(paths[:, 0], commands[:, 0], adjusted[:, 0], float(terminal[0]), True, int(spans[0]))
        return self.accept_exit_input(pack, original, tier, state, previous, tail, floor,
                                      maneuver=name, first_request_in_flight=True)


class LaunchReplayFilter(CheckedExitLaunch, ExitReplayFilter):
    pass


class LaunchWallFilter(CheckedExitLaunch, ExitWallFilter):
    pass
