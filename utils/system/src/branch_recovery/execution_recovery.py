"""Application-aligned departure and renewal in the existing v13 shield."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.local_goal.bounded_task_search import FastMap
from src.local_goal.nonholonomic_task_path import plan
from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch
from src.stage3a.safety import wrap

from .forward_escape import ForwardEscapeFilter
from .kinematic_route import KinematicRoute


class ExecutionRecoveryFilter(ForwardEscapeFilter):
    """Propose checked turn-and-merge motion when the original exit is fading."""

    recovery_deadline = np.inf
    recovery_stalled_ticks = 0
    recovery_lead_state = None

    def __init__(self, *args):
        super().__init__(*args)
        self.recovery_event = None
        self.last_search = -1000

    def solve(self, state, nominal, previous, belief, map_):
        self.recovery_event = None
        self.lease = None
        self.application = state, previous, belief.tick
        u, status = super().solve(state, nominal, previous, belief, map_)
        if self.lease is not None:
            # The parent environment discards this certificate on overrun.
            if not (self.detail["finite_recovery_valid"] and self.detail["strict_terminal_rest"]
                    and self.detail["strict_prefix_margin"] >= 0.):
                raise AssertionError("task renewal lost its original full-window check")
            self.certificate["task_lease"] = self.lease
        return u, status

    def room(self, reserve_ms=8.):
        return 1000. * (self.recovery_deadline - perf_counter()) - reserve_ms

    def route_cost(self, states, reference=None):
        nav = reference if reference is not None else self.navigator
        points = states[:, :2]
        waypoint = nav.waypoints[nav.nearest(points)]
        relative = waypoint - points
        heading = np.abs(wrap(np.arctan2(relative[:, 1], relative[:, 0]) - states[:, 2]))
        distance = nav.distance(points)
        distance = np.where(np.isfinite(distance), distance, np.linalg.norm(points - self.goal, axis=1))
        distance[np.linalg.norm(points - self.goal, axis=1) < self.cfg["goal_radius"]] = 0.
        return distance + self.cfg["vehicle_length"] * np.minimum(1., heading / np.pi)

    def progress(self, path, reference=None):
        # Two successive moving windows, with the same stopped verification
        # tail as v13. Distance alone can favor steering into a dead end.
        period = min(self.cfg["target_period_steps"], self.brake_tick // 2)
        first = np.linalg.norm(path[period, :, :2] - path[0, :, :2], axis=1)
        second = np.linalg.norm(path[2 * period, :, :2] - path[period, :, :2], axis=1)
        goal = (np.linalg.norm(path[:, :, :2] - self.goal, axis=2)
                < self.cfg["goal_radius"]).any(axis=0)
        start = self.route_cost(path[0], reference)
        end = self.route_cost(path[2 * period], reference)
        gain = start - end
        return first, second, goal, gain

    def departure_paths(self, state, previous):
        """Curvature bias for departure, then state feedback to rejoin the route."""
        c = self.cfg
        steer = c["kmax"] * np.tile([-1., -.5, 0., .5, 1.], 2)
        speed = np.repeat([.65, min(1.6, c["vmax"])], 5)
        n = len(speed)
        path = np.empty((self.steps + 1, n, 4))
        u = np.empty((self.steps, n, 2))
        path[0] = state
        last = np.broadcast_to(previous, (n, 2))
        launch = min(6, self.brake_tick // 2)
        rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
        lower, upper = [c["amin"], -c["kmax"]], [c["amax"], c["kmax"]]
        brake = np.broadcast_to([c["amin"], 0.], (n, 2))
        preset = np.zeros(n, dtype=int)
        if state[3] < .2:
            # A stopped vehicle can change curvature without turning its
            # body. Slow launches can use this to travel a tighter entry arc.
            preset[:5] = np.minimum(
                np.ceil(np.abs(steer[:5] - previous[1]) / rate[1]).astype(int),
                self.cfg["target_period_steps"] // 2)
        for i in range(self.steps):
            if i < self.brake_tick:
                desired = self.navigator.actions(path[i], speed)
                launching = i < preset + launch
                target = np.where(i < preset, 0., speed)
                desired[launching, 0] = 1.8 * (target[launching] - path[i, launching, 3])
                desired[launching, 1] = steer[launching]
            else:
                desired = brake
            u[i] = np.clip(desired, np.maximum(lower, last - rate), np.minimum(upper, last + rate))
            path[i + 1] = move_batch(path[i], u[i], c["dt"], c["vmax"])
            last = u[i]
        return path, u

    def task_reference(self, state, previous, tick):
        """Search with the actual committed lead, not a second held interval."""
        guide = SimpleNamespace(query=lambda poses: self.navigator.distance(poses[:, :2]))
        path, controls, detail = plan(
            FastMap(self.map), self.recovery_lead_state, self.goal, self.cfg, guide,
            initial_control=previous,
            settings=dict(maximum_nodes=160, time_limit_s=min(.008, self.room(16.) / 1000.)))
        if path is None:
            return None, None, detail["termination"]
        goal_tick = np.flatnonzero(np.linalg.norm(path[:, :2] - self.goal, axis=1)
                                   < self.cfg["goal_radius"])
        if not len(goal_tick) or goal_tick[0] - 1 > self.cfg["max_steps"] - tick:
            return None, None, "insufficient_task_time"
        diff = path[1] - state
        diff[2] = wrap(diff[2])
        if np.max(np.abs(diff)) > 1.e-8:
            return None, None, "application_state_mismatch"
        return KinematicRoute(self.navigator, path[1:]), (path[1:], controls[1:]), "goal"

    def reference_paths(self, state, previous, reference):
        """Vary the arrival time and stop pose on one feasible static route."""
        c = self.cfg
        states, controls = reference
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1))]
        ends = np.minimum(np.array([self.brake_tick - 9, self.brake_tick - 4, self.brake_tick,
                                    self.brake_tick - 4, self.brake_tick, self.brake_tick]), len(controls))
        exact = np.array([True, True, True, False, False, False])
        speed = np.array([1., 1., 1., .68, .60, .85])
        path = np.empty((self.steps + 1, len(ends), 4))
        u = np.empty((self.steps, len(ends), 2))
        path[0] = state
        travelled = np.zeros(len(ends))
        last = previous
        rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
        lower, upper = [c["amin"], -c["kmax"]], [c["amax"], c["kmax"]]
        for i in range(self.steps):
            desired = np.broadcast_to([c["amin"], 0.], (len(ends), 2))
            if i < ends.max():
                sample = np.minimum(len(controls) - 1, np.searchsorted(arc, travelled, side="right") - 1)
                target_speed = speed * np.maximum(.45, states[sample + 1, 3])
                tracked = np.column_stack((1.8 * (target_speed - path[i, :, 3]), controls[sample, 1]))
                onward = np.where(exact[:, None], controls[min(i, len(controls) - 1)], tracked)
                desired = np.where((i < ends)[:, None], onward, desired)
            u[i] = np.clip(desired, np.maximum(lower, last - rate), np.minimum(upper, last + rate))
            path[i + 1] = move_batch(path[i], u[i], c["dt"], c["vmax"])
            travelled += np.linalg.norm(path[i + 1, :, :2] - path[i, :, :2], axis=1)
            last = u[i]
        return path, u

    def inspect(self, path, controls, tick):
        # Extend the stopped witness by the new sample at the next window
        # boundary. Queries still use the current support at absolute ticks.
        c = self.cfg
        previous = controls[-1]
        rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
        tail = np.clip(np.broadcast_to([c["amin"], 0.], previous.shape), previous - rate, previous + rate)
        following = move_batch(path[-1], tail, c["dt"], c["vmax"])
        longer = np.concatenate((path, following[None]))
        adjusted = self.adjusted(longer, tick)
        stopped = (path[self.stop_tick:, :, 3] == 0.).all(axis=0) & (controls[-1, :, 0] <= 0.)
        static = stopped & (adjusted[:, :, 0].min(axis=0) >= 0.)
        margin = adjusted.min(axis=(0, 2))
        valid = static & (margin >= 0.)
        return valid, static, margin, adjusted

    def append_choice(self, pack, path, controls, adjusted, terminal, invariant, previous, *, finite=True):
        """Pass the selected path and its safety class to the original solver."""
        u = controls[0]
        moving = np.linalg.norm(path[12, :2] - path[0, :2]) > .15
        extra = dict(
            path=path[:, None], controls=controls[:, None], valid=finite, static_valid=True,
            invariant_valid=invariant, moving=moving, direction=wrap(path[12, 2] - path[0, 2]),
            margin=adjusted[:-1].min(), immediate=adjusted[:9].min(),
            dwell=adjusted[self.stop_tick:-1].min(), terminal_margin=terminal,
            static_margin=adjusted[:-1, 0].min(), route=self.navigator.distance(path[-1, :2])[0],
            search_route=self.lookout.distance(path[-1, :2])[0],
            tv=np.linalg.norm(np.diff(np.vstack((previous, controls)), axis=0) / SCALE, axis=1).sum(),
            score=np.sum(((u - self.proposal_action) / SCALE) ** 2))
        for key, value in extra.items():
            axis = 1 if key in {"path", "controls"} else 0
            pack[key] = np.concatenate((pack[key], np.atleast_1d(value)), axis=axis)
        return len(pack["valid"]) - 1

    def choose_retained(self, pack, original, previous_cert, tick):
        if previous_cert is None or "task_lease" not in previous_cert:
            return None
        lease = previous_cert["task_lease"]
        if not (tick == previous_cert["origin_tick"] + 1 and lease["left"] > 0
                and not self.handover["discarded"]):
            return None
        # The native v13 bank already carries and recomputes this suffix.
        index = 2 * len(self.policies) + 3
        if self.committed is None or not pack["valid"][index]:
            return None
        if pack["invariant_valid"][original] and not pack["invariant_valid"][index]:
            return None
        if not np.allclose(pack["controls"][:-1, index], previous_cert["controls"][1:],
                           rtol=0., atol=1.e-8):
            return None
        path, u = pack["path"][:, index:index + 1], pack["controls"][:, index:index + 1]
        first, second, goal, gain = self.progress(path, lease["reference"])
        moves = self.two_window_motion(first, second, allow_delayed=lease["staging"])
        if not (goal[0] or (moves[0] and gain[0] > .05)):
            return None
        valid, _, margin, _ = self.inspect(path, u, tick)
        if not valid[0]:
            return None
        self.lease = dict(lease, left=lease["left"] - 1)
        self.recovery_event = dict(kind="renewed", selected=True, origin=lease["origin"],
                                   extended_margin_m=float(margin[0]), gain_m=float(gain[0]))
        return index

    @staticmethod
    def two_window_motion(first, second, allow_delayed=False):
        # A bounded curvature preset counts only if it has a distinct,
        # moving second window. Merely parking cannot earn a lease.
        return ((first > .18) & (second > .18)
                | (allow_delayed & (second > .35) & (first + second > .45)))

    def select(self, pack, nominal):
        original, reason = super().select(pack, nominal)
        state, previous, tick = self.application
        previous_cert = self.certificate
        if self.room() < 3.:
            return original, reason
        index = self.choose_retained(pack, original, previous_cert, tick)
        if index is not None:
            return self.use(pack, original, index)
        base = pack["path"][:, original:original + 1]
        first, second, goal, gain = self.progress(base)
        original_tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        mobile = int((original_tier & pack["moving"]).sum())
        fading = mobile <= 8 and gain[0] < .35
        losing_route = mobile <= 20 and first[0] + second[0] - gain[0] > .65 and gain[0] < .8
        near_stop = state[3] < .55 and (first[0] < .35 or second[0] < .25)
        stalled = self.recovery_stalled_ticks >= 8 and gain[0] < .35
        can_continue = bool(pack["valid"][original] and first[0] >= .35 and second[0] >= .25)
        if (can_continue and mobile > 8 and not (near_stop or stalled)) or (
                can_continue and state[3] >= .55 and not stalled):
            if losing_route or fading:
                self.recovery_event = dict(kind="preserved", selected=False,
                                           eligible_original_moving=mobile,
                                           reason="original_has_two_moving_windows")
            return original, reason
        if (goal[0] or not (fading or near_stop or stalled)
                or tick - self.last_search < (8 if state[3] < .1 else 4)
                or tick >= self.cfg["max_steps"] - 12):
            return original, reason
        self.last_search = tick
        began = perf_counter()
        self.recovery_event = event = dict(
            kind="searched", selected=False, eligible_original_moving=mobile,
            original_gain_m=float(gain[0]), original_input=pack["controls"][0, original].tolist(),
            reason="fading_exit" if fading else "near_stop" if near_stop else "stalled")

        reference = reference_u = None
        if self.room(16.) > 3. and self.recovery_lead_state is not None:
            reference, reference_u, event["static_search"] = self.task_reference(state, previous, tick)
        if reference_u is not None:
            path, u = self.reference_paths(state, previous, reference_u)
        else:
            path, u = self.departure_paths(state, previous)
        if self.room() < 3.:
            event.update(reason="budget_before_check", generated=path.shape[1],
                         compute_ms=1000. * (perf_counter() - began))
            return original, reason
        valid, static, margin, adjusted = self.inspect(path, u, tick)
        t1, t2, reaches, gains = self.progress(path, reference)
        original_gain = self.progress(base, reference)[-1][0] if reference is not None else gain[0]
        terminal = self.terminal_margin(path[-1, :, :2])[0]
        invariant = valid & (terminal >= 0.)
        staging = (state[3] < .2 and reference is None) & (np.abs(u[0, :, 1] - previous[1]) > 1.e-6)
        target = (gains >= max(.35, float(original_gain) + .25)) & self.two_window_motion(t1, t2, staging)
        better = valid & (reaches | target)
        if pack["invariant_valid"][original]:
            better &= invariant
        eligible = np.flatnonzero(better)
        if len(eligible):
            exits = self.has_forward_exit(path[-1, eligible])
            eligible = eligible[exits | reaches[eligible]]
        event.update(generated=path.shape[1], passed_static=int(static.sum()),
                     passed_dynamic=int(valid.sum()), passed_task=len(eligible),
                     original_gain_on_task_m=float(original_gain), best_gain_on_task_m=float(gains.max()),
                     best_checked_gain_m=float(gains[valid].max()) if valid.any() else None,
                     best_margin_m=float(margin.max()),
                     compute_ms=1000. * (perf_counter() - began))
        if not len(eligible) or self.room() <= 0.:
            return original, reason
        cost = gains[eligible] + 4. * reaches[eligible] + .15 * np.clip(margin[eligible], 0., 1.)
        chosen = int(eligible[cost.argmax()])
        index = self.append_choice(pack, path[:, chosen], u[:, chosen], adjusted[:, chosen],
                                   float(terminal[chosen]), invariant[chosen], previous)
        self.lease = dict(left=min(5, self.cfg["target_period_steps"] - 1), origin=tick,
                          reference=reference, staging=bool(staging[chosen]))
        event.update(kind="task_prefix" if reference is not None else "new_departure", selected=True,
                     origin=tick, gain_m=float(gains[chosen]),
                     extended_margin_m=float(margin[chosen]),
                     first_window_m=float(t1[chosen]), next_window_m=float(t2[chosen]))
        return self.use(pack, original, index)

    def use(self, pack, original, index):
        self.escape = None
        self.recovery_event.update(original_plan=original, chosen_plan=index,
                                   planned_input=pack["controls"][0, index].tolist(),
                                   input_changed=bool(np.max(np.abs(
                                       pack["controls"][0, index] - pack["controls"][0, original])) > 1.e-6))
        return index, "invariant" if pack["invariant_valid"][index] else "finite_only"
