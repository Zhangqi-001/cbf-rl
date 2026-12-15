"""A checked approach and a separate checked departure at an absolute tick."""

from time import perf_counter

import numpy as np

from src.stage3a.safety import wrap

from .execution_recovery import ExecutionRecoveryFilter
from .forward_escape import ForwardEscapeFilter
from .spacetime_search import acceptance_search, checked_departures, choose_diverse, search


class ContingentRecoveryFilter(ExecutionRecoveryFilter):
    def __init__(self, *args):
        super().__init__(*args)
        self.last_attempt = None

    def follow_contract(self, pack, original, tick):
        cert = self.certificate
        lease = cert.get("task_lease") if cert is not None else None
        if not lease or self.handover["discarded"] or tick != cert["origin_tick"] + 1:
            return None
        departure = lease["departure"]
        if tick >= departure["tick"] + 2 * self.cfg["target_period_steps"]:
            return None
        if self.room(7.) < 5.:
            return None

        state, previous, _ = self.application
        departing = tick == departure["tick"]
        if departing:
            error = state - departure["path"][0]
            error[2] = wrap(error[2])
            if (np.max(np.abs(error)) > 1.e-8
                    or not np.allclose(previous, lease["departure_previous"], rtol=0., atol=1.e-8)):
                return None
            path = departure["path"][:, None]
            controls = departure["controls"][:, None]
            index = None
        else:
            # The legacy bank rebuilds this exact suffix from the application state.
            index = 2 * len(self.policies) + 3
            if self.committed is None or not np.allclose(
                    pack["controls"][:-1, index], cert["controls"][1:], rtol=0., atol=1.e-8):
                return None
            path = pack["path"][:, index:index + 1]
            controls = pack["controls"][:, index:index + 1]
        valid, _, margin, adjusted = self.inspect(path, controls, tick)
        terminal = self.terminal_margin(path[-1, :, :2])[0]
        invariant = bool(valid[0] and terminal[0] >= 0.)
        if not valid[0] or (pack["invariant_valid"][original] and not invariant):
            return None
        if tick < departure["tick"]:
            # Recheck the as-yet unapplied branch with legal support from this boundary.
            valid_exit, _, exit_gap, _ = self.inspect(
                departure["path"][:, None], departure["controls"][:, None], departure["tick"])
            if not valid_exit[0]:
                return None
            exit_margin = float(exit_gap[0])
        else:
            exit_margin = float(margin[0])
        if self.room(7.) <= 0.:
            return None
        if departing:
            index = self.append_choice(pack, path[:, 0], controls[:, 0], adjusted[:, 0],
                                       float(terminal[0]), invariant, previous)
        self.lease = lease
        self.recovery_event = dict(kind="contingent_departure" if departing else "contingent_retained",
                                   origin=lease["origin"], selected=True,
                                   stop_tick=lease["stop_tick"], departure_tick=departure["tick"],
                                   extended_margin_m=float(margin[0]), exit_margin_m=exit_margin)
        return self.use(pack, original, index)

    def plan_contract(self, pack, original, state, previous, tick, wait_ticks, deadline, event):
        """Compare an early stop and exit pair with the original stopped backup."""
        period = self.cfg["target_period_steps"]
        guide = self.navigator
        require_invariant = bool(pack["invariant_valid"][original])
        eligible = pack["invariant_valid"] if require_invariant else pack["valid"]
        ids = np.r_[original, np.flatnonzero(eligible & (np.arange(len(eligible)) != original))]
        if wait_ticks:
            prefix = pack["controls"][:wait_ticks, original, None, :]
            ids = ids[np.all(np.abs(pack["controls"][:wait_ticks, ids] - prefix) <= 1.e-8, axis=(0, 2))]
        path, controls = pack["path"][:, ids], pack["controls"][:, ids]
        event["generated"] = int(path.shape[1])
        optional_ms = min(10., 1000. * (deadline - perf_counter()) - 12.)
        if optional_ms >= 5.:
            if wait_ticks:
                novel_p, novel_u, stats = acceptance_search(
                    self, state, previous, tick, guide, path[:, 0], controls[:, 0],
                    wait_ticks, limit_ms=optional_ms)
            else:
                novel_p, novel_u, stats = search(self, state, previous, tick, guide,
                                                limit_ms=optional_ms, max_layers=4)
            event["spacetime"] = stats
            if novel_p is not None:
                path = np.concatenate((path, novel_p), axis=1)
                controls = np.concatenate((controls, novel_u), axis=1)
                event["generated"] = int(path.shape[1])

        valid, static, gap, adjusted = self.inspect(path, controls, tick)
        terminal = self.terminal_margin(path[-1, :, :2])[0]
        invariant = valid & (terminal >= 0.)
        event.update(passed_static=int(static.sum()), passed_dynamic=int(valid.sum()))
        rest = np.logical_and.accumulate(path[::-1, :, 3] == 0., axis=0)[::-1]
        stops = rest.argmax(axis=0)
        arrival_ok = (stops >= max(1, wait_ticks)) & (stops <= 3 * period)
        pool = np.flatnonzero((invariant if require_invariant else valid) & arrival_ok)
        if len(pool):
            pool = pool[self.has_forward_exit(path[stops[pool], pool])]
        event["safe_waits"] = len(pool)
        if not len(pool):
            event["reason"] = "no_checked_wait"
            return None
        parked = path[stops[pool], pool]
        rank = self.route_cost(parked, guide) + .03 * stops[pool] - .5 * np.clip(gap[pool], 0., 2.)
        shortlist = pool[choose_diverse(parked, controls[stops[pool] - 1, pool], rank, 3)]

        best = None
        baseline_score = -np.inf
        candidates = np.union1d([0], shortlist) if 0 in pool else shortlist
        slots = np.repeat(candidates, 3)
        releases = stops[slots] + np.tile([1, period // 2, period], len(candidates))
        safe_time = (releases < self.steps) & (tick + releases + 2 * period < self.cfg["max_steps"])
        slots, releases = slots[safe_time], releases[safe_time]
        if not len(slots) or perf_counter() >= deadline:
            event["reason"] = "exit_time_or_budget"
            return None
        exits, counts = checked_departures(self, path[releases, slots], controls[releases - 1, slots],
                                          tick + releases, guide, deadline)
        event.update(counts)
        for exit_plan in exits:
            j = exit_plan["candidate"]
            slot, release = slots[j], releases[j]
            end = exit_plan["path"][2 * period:2 * period + 1]
            score = (-self.route_cost(end, guide)[0] - .03 * release
                     + .4 * min(float(gap[slot]), exit_plan["margin"], 2.)
                     + 10. * exit_plan["reaches"])
            if slot == 0:
                baseline_score = max(baseline_score, score)
            if best is None or score > best[0]:
                best = score, slot, release, exit_plan
        if best is None:
            event["reason"] = "no_checked_exit"
            return None
        if self.room(7.) <= 0.:
            event["reason"] = "planning_budget"
            return None

        score, slot, release, departure = best
        # If the default has its own checked exit, require a substantive gain to divert it.
        if slot != 0 and score < baseline_score + .25:
            event["reason"] = "original_has_checked_exit"
            return None
        if slot == 0 and not departure["reaches"] and self.two_window_motion(
                *self.progress(path[:, :1], guide)[:2])[0]:
            event["reason"] = "original_keeps_moving"
            return None
        index = self.append_choice(pack, path[:, slot], controls[:, slot], adjusted[:, slot],
                                   float(terminal[slot]), bool(invariant[slot]), previous)
        self.lease = dict(origin=tick, stop_tick=int(tick + stops[slot]), departure=departure,
                          departure_previous=controls[release - 1, slot].copy())
        event.update(kind="contingent_approach", selected=True, origin=tick,
                     stop_tick=self.lease["stop_tick"], hold_ticks=int(release - stops[slot]),
                     wait_position=path[stops[slot], slot, :3].tolist(),
                     departure_tick=departure["tick"],
                     departure_first_input=departure["controls"][0].tolist(),
                     exit_goal=departure["reaches"], exit_gain_m=departure["gain"],
                     exit_margin_m=departure["margin"], extended_margin_m=float(gap[slot]))
        return index

    def select(self, pack, nominal):
        original, reason = ForwardEscapeFilter.select(self, pack, nominal)
        state, previous, tick = self.application
        retained = self.follow_contract(pack, original, tick)
        if retained is not None:
            return retained

        ctx = self.acceptance_context
        period = self.cfg["target_period_steps"]
        if not (len(self.occupancy.active) and period <= tick < self.cfg["max_steps"] - 3 * period):
            return original, reason
        first, second, goal, gain = (v[0] for v in self.progress(pack["path"][:, original:original + 1]))
        tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        mobile = int((tier & pack["moving"]).sum())
        weak = (mobile <= 9 and (gain < .45 or second < .35)) or (
            mobile <= 18 and first + second - gain > 1. and gain < .65)
        if goal or not weak or self.room(8.) < 17.:
            return original, reason
        wait = ctx["expected_wait_ticks"]
        if wait > period // 2:
            return original, reason
        # A packet is distinct from the active one. Replan once in a risk
        # period unless a newly observed detection or a support expansion changes it.
        risk = (tick // period, ctx["detected"])
        serial = ctx["pending_serial"]
        if self.last_attempt is not None:
            old_risk, old_serial, old_tick = self.last_attempt
            if tick - old_tick < period // 2 or (risk == old_risk and (
                    serial == old_serial or not self.occupancy.audit["unexpected_current_edges"])):
                return original, reason
        self.last_attempt = risk, serial, tick
        began = perf_counter()
        deadline = began + min(29., self.room(8.)) / 1000.
        self.recovery_event = event = dict(
            kind="contingent_search", selected=False, pending_serial=serial,
            risk_period=risk[0], expected_wait_ticks=wait, estimated_admission_margin_ms=ctx["margin_ms"],
            original_window_m=[float(first), float(second)], original_gain_m=float(gain),
            eligible_original_moving=mobile)
        choice = self.plan_contract(pack, original, state, previous, tick, wait, deadline, event)
        event["compute_ms"] = 1000. * (perf_counter() - began)
        if choice is None:
            return original, reason
        return self.use(pack, original, choice)
