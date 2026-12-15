"""Closed-loop maneuver choices in the bank checked at the application state."""

from time import perf_counter

import numpy as np

from src.stage3a.safety import wrap
from src.stage3d.safety import DynamicTerminalFilter

from .feedback_env import FeedbackRecoveryEnv


ANCHOR = np.array([0., 0., 0., -.9], np.float32)


class GroundedManeuverFilter(DynamicTerminalFilter):
    def select(self, pack, nominal):
        mode, speed, turn, _ = self.maneuver
        if mode == 0:
            return super().select(pack, nominal)

        # Keep the original invariant-before-finite priority for all modes.
        invariant = pack["invariant_valid"]
        eligible = (invariant if invariant.any() else pack["valid"]) & pack["moving"]
        eligible &= np.isfinite(pack["route"])
        direction = pack["direction"]
        target_turn = .3 * turn
        if mode in (1, 2):
            sign = 1 if mode == 1 else -1
            eligible &= sign * direction > .12
            target_turn = sign * (.2 + .45 * (turn + 1.))
        idx = np.flatnonzero(eligible)
        if not len(idx):
            return super().select(pack, self.anchor_nominal)

        terminal = pack["path"][-1, idx]
        continuation = self.navigator.waypoints[self.navigator.nearest(terminal[:, :2])]
        tangent = continuation - terminal[:, :2]
        heading_error = np.abs(wrap(np.arctan2(tangent[:, 1], tangent[:, 0]) - terminal[:, 2]))
        heading_error[np.linalg.norm(terminal[:, :2] - self.goal, axis=1)
                      < self.cfg["goal_radius"]] = 0.
        speed_error = np.abs(pack["path"][12, idx, 3] - .5 * (speed + 1.) * self.cfg["vmax"])
        # Prefer terminals that can continue toward the goal with little
        # reorientation. Speed and turn parameters rank whole checked paths.
        cost = (pack["route"][idx] + heading_error / self.cfg["kmax"]
                + .5 * speed_error + .5 * np.abs(direction[idx] - target_turn) / self.cfg["kmax"]
                + .05 * pack["tv"][idx])
        chosen = int(idx[np.argmin(cost)])
        return chosen, "invariant" if invariant[chosen] else "finite_only"


class GroundedRecoveryEnv(FeedbackRecoveryEnv):
    def reset(self, **kwargs):
        self.refined_route_setup_ms = 0.
        self.route_refined = False
        self.coarse_route_disconnected = False
        self.kinematic_setup_ms = 0.
        self.kinematic_route_search = None
        return super().reset(**kwargs)

    def observe(self):
        if not isinstance(self.safety, GroundedManeuverFilter):
            if self.tick == 0 and (self.cfg.get("refine_disconnected_route")
                                   or self.cfg.get("kinematic_route")):
                index = self.navigator.nearest(self.ego[:2])[0]
                self.coarse_route_disconnected = not np.isfinite(self.navigator.cost[index])
                if self.coarse_route_disconnected and self.cfg.get("kinematic_route"):
                    from .kinematic_route import generate_prior

                    started = perf_counter()
                    self.navigator, self.kinematic_route_search = generate_prior(
                        self.navigator, self.map, self.ego, self.committed, self.cfg)
                    self.kinematic_setup_ms = 1000. * (perf_counter() - started)
                elif self.coarse_route_disconnected:
                    from .refined_route import recover_route

                    started = perf_counter()
                    original = self.navigator
                    self.navigator = recover_route(original, self.map, self.ego[:2])
                    self.route_refined = self.navigator is not original
                    self.refined_route_setup_ms = 1000. * (perf_counter() - started)
            filter_class = GroundedManeuverFilter
            if self.cfg.get("execution_recovery"):
                from .execution_recovery import ExecutionRecoveryFilter

                if not (self.cfg.get("forward_escape") and self.cfg.get("kinematic_route")
                        and self.cfg.get("retained_backup")) or self.cfg.get("terminal_renewal"):
                    raise ValueError("Execution recovery extends the v13 executor.")
                if self.cfg.get("contingent_recovery"):
                    from .contingent_recovery import ContingentRecoveryFilter

                    filter_class = ContingentRecoveryFilter
                elif self.cfg.get("dynamic_recovery"):
                    from .dynamic_recovery import DynamicRecoveryFilter

                    filter_class = DynamicRecoveryFilter
                else:
                    filter_class = ExecutionRecoveryFilter
            elif self.cfg.get("terminal_renewal"):
                from .terminal_renewal import TerminalRenewalFilter

                filter_class = TerminalRenewalFilter
            elif self.cfg.get("forward_escape"):
                from .forward_escape import ForwardEscapeFilter

                filter_class = ForwardEscapeFilter
            self.safety = filter_class(
                self.cfg, self.navigator, self.goal, "dynamic_terminal_handover")
            self.safety.map = self.map
        return super().observe()

    def outcome(self, info):
        result = super().outcome(info)
        if self.cfg.get("refine_disconnected_route"):
            result.update(route_refined=self.route_refined,
                          coarse_route_disconnected=self.coarse_route_disconnected,
                          refined_route_setup_ms=self.refined_route_setup_ms)
        if self.cfg.get("terminal_renewal"):
            result.update(renewal_checks=self.safety.renewal_checks,
                          renewal_switches=self.safety.renewal_switches,
                          renewal_input_changes=self.safety.renewal_input_changes,
                          renewal_input_changes_dispatched=self.renewal_input_changes_dispatched,
                          renewal_preserved_egress=self.safety.renewal_preserved_egress,
                          renewal_preserved_input=self.safety.renewal_preserved_input)
        if self.cfg.get("kinematic_route"):
            result.update(coarse_route_disconnected=self.coarse_route_disconnected,
                          kinematic_setup_ms=self.kinematic_setup_ms,
                          kinematic_route_search=self.kinematic_route_search)
        if self.cfg.get("forward_escape"):
            result.update(escape_switches=self.safety.escape_switches,
                          escape_input_changes=self.safety.escape_input_changes,
                          escape_input_changes_dispatched=self.escape_inputs_dispatched)
        return result

    def recovery_context(self):
        # Some reachable exits close before the first positive observation.
        return bool(len(self.belief.active))

    def solve_option(self, option, state, nominal, previous, belief):
        self.safety.maneuver = option
        self.safety.anchor_nominal = self.option_control(ANCHOR, state) if option[0] else nominal
        return super().solve_option(option, state, nominal, previous, belief)
