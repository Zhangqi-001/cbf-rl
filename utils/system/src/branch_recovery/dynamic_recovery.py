"""Opt-in dynamic-occupancy recovery for the v13 application boundary."""

from time import perf_counter

import numpy as np

from .execution_recovery import ExecutionRecoveryFilter
from .forward_escape import ForwardEscapeFilter
from .spacetime_search import acceptance_search, moving_exit, restart_options, search


class DynamicRecoveryFilter(ExecutionRecoveryFilter):
    def choose_retained(self, pack, original, previous_cert, tick):
        if previous_cert is not None:
            lease = previous_cert.get("task_lease")
            if lease and lease.get("was_detected") != self.detected:
                return None
        return super().choose_retained(pack, original, previous_cert, tick)

    def solve(self, state, nominal, previous, belief, map_):
        self.detected = bool(belief.detected_ever)
        return super().solve(state, nominal, previous, belief, map_)

    def acceptance_contract(self, pack, original, state, previous, tick):
        """Build a fallback-prefix contract before a pending packet is late."""
        context = getattr(self, "acceptance_context", {})
        if not context or self.room(18.) < 6.:
            return None
        wait_ticks = int(context.get("expected_wait_ticks", 0))
        if wait_ticks <= 0 and not context.get("proactive", False):
            return None
        if tick < 3 * self.cfg["target_period_steps"] or tick >= self.cfg["max_steps"] - 16:
            return None
        tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        mobile = int((tier & pack["moving"]).sum())
        if not context.get("proactive", False) and mobile > 18:
            return None
        fallback_path = pack["path"][:, original]
        fallback_controls = pack["controls"][:, original]
        guide = self.navigator
        started = perf_counter()
        path, controls, statistics = acceptance_search(
            self, state, previous, tick, guide, fallback_path, fallback_controls,
            max(1, wait_ticks), limit_ms=min(8., self.room(14.)))
        event = dict(kind="acceptance_search", selected=False, pending_serial=context.get("pending_serial"),
                     expected_wait_ticks=wait_ticks, expected_wait_ms=context.get("pending_wait_ms", 0.),
                     expected_extra_ms=context.get("expected_extra_ms", 0.),
                     proactive=bool(context.get("proactive", False)),
                     eligible_original_moving=mobile, acceptance=statistics)
        if path is None or self.room() < 3.:
            event.update(reason="no_prefix_suffix", compute_ms=1000. * (perf_counter() - started))
            self.recovery_event = event
            return None
        valid, static, margin, adjusted = self.inspect(path, controls, tick)
        terminal = self.terminal_margin(path[-1, :, :2])[0]
        invariant = valid & (terminal >= 0.)
        waits, _ = restart_options(self, path, controls, tick, guide)
        p1, p2, reaches, gain = self.progress(path, guide)
        task = valid & np.isfinite(waits) & (p1 > .18) & ((p2 > .18) | reaches)
        if pack["invariant_valid"][original]:
            task &= invariant
        choices = np.flatnonzero(task)
        restart_values = waits[valid & np.isfinite(waits)]
        event.update(generated=int(path.shape[1]), passed_static=int(static.sum()),
                     passed_dynamic=int(valid.sum()), restart_candidates=int(np.isfinite(waits).sum()),
                     passed_task=int(len(choices)), best_margin_m=float(margin.max()),
                     best_restart_score=float(restart_values.max()) if len(restart_values) else None,
                     compute_ms=1000. * (perf_counter() - started))
        if not len(choices):
            self.recovery_event = event
            return None
        score = waits[choices] + gain[choices] + .4 * np.clip(margin[choices], 0., 2.)
        chosen = int(choices[np.argmax(score)])
        index = self.append_choice(pack, path[:, chosen], controls[:, chosen], adjusted[:, chosen],
                                    float(terminal[chosen]), bool(invariant[chosen]), previous)
        self.lease = dict(left=self.cfg["target_period_steps"] - 1, origin=tick,
                          reference=guide, staging=True, was_detected=self.detected,
                          acceptance_wait_ticks=wait_ticks,
                          pending_serial=context.get("pending_serial"))
        event.update(kind="acceptance_contract", selected=True, origin=tick, chosen_plan=index,
                     waiting_exit_score=float(waits[chosen]), gain_m=float(gain[chosen]),
                     extended_margin_m=float(margin[chosen]),
                     first_window_m=float(p1[chosen]), next_window_m=float(p2[chosen]))
        self.recovery_event = event
        return self.use(pack, original, index)

    def select(self, pack, nominal):
        original, reason = ForwardEscapeFilter.select(self, pack, nominal)
        state, previous, tick = self.application
        if self.room() < 4.:
            return original, reason
        if self.cfg.get("acceptance_aware"):
            contract = self.acceptance_contract(pack, original, state, previous, tick)
            if contract is not None:
                return contract
        retained = self.choose_retained(pack, original, self.certificate, tick)
        if retained is not None:
            return self.use(pack, original, retained)

        base = pack["path"][:, original:original + 1]
        first, second, goal, gain = (x[0] for x in self.progress(base))
        period = self.cfg["target_period_steps"]
        tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        mobile = int((pack["moving"] & tier).sum())
        weakening = mobile <= 9 and gain < .45
        low_motion = state[3] < .65 and (first < .35 or second < .3)
        drift = ((not self.detected or mobile <= 5) and mobile <= 20
                 and first + second - gain > 1. and gain < .65)
        if (goal or not (weakening or low_motion or drift)
                or tick < 4 * period or tick - self.last_search < (7 if state[3] < .12 else 4)
                or tick >= self.cfg["max_steps"] - 12):
            return original, reason
        # A healthy original moving window keeps authority; a novel path must
        # witness a substantive benefit when the active choice is degrading.
        if (mobile > 8 and first > .65 and second > .65 and not drift
                or self.detected and mobile > 8 and first > .35 and second > .3):
            return original, reason
        if self.room(17.) < 8.:
            return original, reason
        self.last_search = tick
        started = perf_counter()
        self.recovery_event = event = dict(
            kind="spacetime_search", selected=False, eligible_original_moving=mobile,
            original_gain_m=float(gain), original_input=pack["controls"][0, original].tolist(),
            reason="low_motion" if low_motion else "weakening" if weakening else "drift")
        guide = None
        if self.room(29.) > 6. and self.recovery_lead_state is not None:
            guide, _, event["static_search"] = self.task_reference(state, previous, tick)
        budget = min(14., self.room(21.))
        if budget < 5.:
            event.update(reason="budget_before_search", compute_ms=1000. * (perf_counter() - started))
            return original, reason
        path, controls, statistics = search(self, state, previous, tick, guide, limit_ms=budget)
        event.update(spacetime=statistics, generated=statistics["witnesses"])
        if path is None or self.room() < 4.:
            event.update(reason="no_witness" if path is None else "budget_before_check",
                         compute_ms=1000. * (perf_counter() - started))
            return original, reason

        valid, static, margins, adjusted = self.inspect(path, controls, tick)
        p1, p2, reaches, task_gain = self.progress(path, guide)
        old_gain = self.progress(base, guide)[-1][0] if guide is not None else gain
        terminal_margin = self.terminal_margin(path[-1, :, :2])[0]
        invariant = valid & (terminal_margin >= 0.)
        moving = self.two_window_motion(p1, p2, allow_delayed=True)
        end_gain = self.route_cost(path[0], guide) - self.route_cost(path[-1], guide)
        good = valid & (reaches | (moving & (task_gain > .3) & (end_gain > .25)))
        if pack["invariant_valid"][original]:
            good &= invariant
        choices = np.flatnonzero(good)
        if len(choices):
            choices = choices[self.has_forward_exit(path[-1, choices]) | reaches[choices]]
        if self.cfg.get("waiting_exit") and not len(choices):
            # Let the explicit waiting contract decide whether a full witness
            # is useful. The ordinary spacetime arm keeps the stricter
            # progress gate above; this branch never bypasses final checks.
            pool = np.flatnonzero(valid & invariant if pack["invariant_valid"][original]
                                  else valid)
            choices = pool[self.has_forward_exit(path[-1, pool])] if len(pool) else pool
        exits = np.full(len(choices), -np.inf)
        waits = np.full(len(choices), -np.inf)
        if len(choices) and self.room(12.) > 5.:
            # Evaluate a different *moving* suffix at a common planned
            # handoff. Its braking fallback must pass the whole original window.
            prelim = task_gain[choices] + end_gain[choices] + 1.5 * np.clip(margins[choices], 0., 2.)
            order = np.argsort(-prelim - 10. * reaches[choices], kind="stable")[:3]
            choices = choices[order]
            competing = np.concatenate((base, path[:, choices]), axis=1)
            competing_u = np.concatenate((pack["controls"][:, original:original+1], controls[:, choices]), axis=1)
            exit_all = moving_exit(self, competing, competing_u, tick, guide)
            exits = exit_all[1:]
            old_has_exit = bool(np.isfinite(exit_all[0]) and pack["valid"][original])
            event.update(base_moving_exit=old_has_exit, moving_exit_count=int(np.isfinite(exits).sum()))
            adequate = np.isfinite(exits) & ((task_gain[choices] > old_gain + .3) | (not old_has_exit))
            allow = reaches[choices] | adequate
            if self.cfg.get("waiting_exit"):
                wait_all, _ = restart_options(self, competing, competing_u, tick, guide)
                waits = np.asarray(wait_all[1:])
                common = min(len(choices), len(exits), len(waits))
                choices, exits, waits = choices[:common], exits[:common], waits[:common]
                # The waiting contract must have a checked stopped suffix and
                # a future moving witness. A route with only a parking point
                # is not allowed to take authority from a currently moving
                # original plan.
                wait_ok = np.isfinite(waits) & (task_gain[choices] > .15)
                allow = allow[:common] | wait_ok
            else:
                common = min(len(choices), len(exits))
                choices, exits = choices[:common], exits[:common]
                waits = np.full(common, -np.inf)
                allow = allow[:common]
            choices, exits, waits = choices[allow], exits[allow], waits[allow]
        else:
            choices = np.empty(0, int)
        event.update(passed_static=int(static.sum()), passed_dynamic=int(valid.sum()),
                     passed_task=len(choices), original_gain_on_task_m=float(old_gain),
                     best_margin_m=float(margins.max()),
                     best_checked_gain_m=float(task_gain[valid].max()) if valid.any() else None,
                     compute_ms=1000. * (perf_counter() - started))
        if not len(choices) or self.room() <= 0.:
            return original, reason
        score = (task_gain[choices] + end_gain[choices] + 1.2 * np.clip(margins[choices], 0., 2.)
                 + np.where(np.isfinite(exits), exits, 0.)
                 + np.where(np.isfinite(waits), 1.2 * waits, 0.)
                 + 10. * reaches[choices])
        winner = int(score.argmax())
        index = int(choices[winner])
        chosen = self.append_choice(pack, path[:, index], controls[:, index], adjusted[:, index],
                                    float(terminal_margin[index]), invariant[index], previous)
        self.lease = dict(left=period - 1, origin=tick, reference=guide, staging=True,
                          was_detected=self.detected)
        waiting_selected = np.isfinite(waits[winner]) and waits[winner] >= exits[winner]
        event.update(kind="waiting_exit" if waiting_selected else "spacetime_departure",
                     selected=True, origin=tick,
                     gain_m=float(task_gain[index]), extended_margin_m=float(margins[index]),
                     first_window_m=float(p1[index]), next_window_m=float(p2[index]),
                     moving_exit_score=float(exits[winner]) if np.isfinite(exits[winner]) else None,
                     waiting_exit_score=float(waits[winner]) if np.isfinite(waits[winner]) else None)
        return self.use(pack, original, chosen)
