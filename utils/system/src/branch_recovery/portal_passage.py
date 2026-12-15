"""Check stop plans that advance through the island in one maneuver."""

import numpy as np

from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction

from .execution_recovery import ExecutionRecoveryFilter
from .portal_arrival import braking_reach
from .reobservation_approach import ReobservationApproachFilter
from .visibility_fallback import checked_prefix_lengths


def passage_rollouts(portal, state, previous, cfg, steps, stop_tick, first=None):
    """Generate rate-limited through-lane feedback with separate braking times."""
    dt = cfg["dt"]
    vmax = cfg["vmax"]
    amin, amax, kmax = cfg["amin"], cfg["amax"], cfg["kmax"]
    rate = dt * np.array([cfg["a_rate"], cfg["k_rate"]])
    lo, hi = [amin, -kmax], [amax, kmax]
    deceleration = int(np.ceil((vmax / -amin + (amax - amin) / cfg["a_rate"]) / dt))
    latest = max(1, stop_tick - deceleration + 2)
    onsets = np.unique(np.r_[np.arange(1, latest, 2), latest])
    now = state[:2] @ portal.normal
    lateral, onset = np.meshgrid(np.r_[portal.lanes[0], portal.lanes[2], now], onsets, indexing="ij")
    lateral, onset = lateral.ravel(), onset.ravel()
    paths = np.empty((steps + 1, len(onset), 4))
    inputs = np.empty((steps, len(onset), 2))
    paths[0] = state
    prior = np.broadcast_to(previous, (len(onset), 2))
    heading = np.arctan2(portal.direction[1], portal.direction[0])
    sign = portal.direction[0] * portal.normal[1] - portal.direction[1] * portal.normal[0]
    for i in range(steps):
        pose = paths[i]
        desired = np.column_stack((np.where(i < onset, amax, amin),
                                   1.6 * sign * (lateral - pose[:, :2] @ portal.normal)
                                   - 1.9 * np.sin(pose[:, 2] - heading)))
        if i == 0 and first is not None:
            desired[:] = first
        prior = np.clip(desired, np.maximum(lo, prior - rate), np.minimum(hi, prior + rate))
        inputs[i] = prior
        paths[i + 1] = move_batch(pose, prior, dt, vmax)
    return paths, inputs


class PortalPassageFilter(ReobservationApproachFilter):
    """Carry a checked crossing forward, subject to the original fresh tiers."""

    recovery_deadline = np.inf

    def __init__(self, *args):
        super().__init__(*args)
        self.passage = None

    def find_recess(self, state, mapping, belief):
        self.island = self.find_portal(state, mapping)
        return self.island if self.island is not None else super().find_recess(state, mapping, belief)

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        state, previous = self.application
        belief = self.legal_support
        portal = self.island
        if (portal is None or not belief.detected_ever or not len(belief.active)
                or label not in {"finite_only", "static_backup_dynamic_uncertified"}):
            self.passage = None
            return original, label
        exit_line = portal.exit + self.radius
        lease, self.passage = self.passage, None
        if lease is not None and self.certificate is not None:
            choice = self.renew(pack, original, label, lease)
            if choice is not None:
                return choice

        along = state[:2] @ portal.direction
        reach = braking_reach(state[3], self.stop_tick * self.cfg["dt"], self.cfg)
        if not (label == "finite_only" and along < exit_line <= along + reach
                and ExecutionRecoveryFilter.room(self) > 0.):
            return original, label
        self.approach_counts["passage_search"] += 1
        paths, inputs = passage_rollouts(portal, state, previous, self.cfg, self.steps, self.stop_tick)
        stops = paths[-1, :, :2] @ portal.direction
        crosses = (stops >= exit_line) & (paths[self.stop_tick:, :, 3] == 0.).all(axis=0)
        old_stop = pack["path"][-1, original, :2] @ portal.direction
        ids = np.flatnonzero(crosses & (stops >= old_stop))
        if not len(ids):
            return original, label
        paths, inputs, stops = paths[:, ids], inputs[:, ids], stops[ids]
        adjusted = self.margins(paths)
        passed = adjusted[:-1].min(axis=(0, 2)) >= 0.
        passed &= self.has_forward_exit(paths[-1])
        if not passed.any() or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, label
        chosen = int(np.argmax(np.where(passed, stops, -np.inf)))
        path, controls = paths[:, chosen], inputs[:, chosen]
        self.passage = (belief.tick, path, controls)
        return self.accept(pack, original, path, controls, adjusted[:, chosen], "passage_started")

    def margins(self, paths):
        return self.adjusted(np.concatenate((paths, paths[-1:])), self.legal_support.tick)

    def renew(self, pack, original, label, lease):
        origin, path, controls = lease
        state, previous = self.application
        belief = self.legal_support
        offset = belief.tick - origin
        if (not 0 < offset < self.steps or self.certificate["origin_tick"] != belief.tick - 1
                or not np.allclose(path[offset], state, rtol=0., atol=1e-8)
                or not np.allclose(controls[offset - 1], previous, rtol=0., atol=1e-8)
                or (state[3] == 0. and not np.any(path[offset:, 3] > 0.))):
            return None
        shifted = np.concatenate((controls[offset:], np.repeat(controls[-1:], offset, axis=0)))
        predicted = prediction(state, shifted, self.cfg)
        margins = self.margins(predicted[:, None])[:, 0]
        # Keep the full original stopping and dwell evidence as well as the
        # current evaluation tier. A previously checked path cannot override it.
        if (margins[:self.steps - offset + 1].min() < 0. or margins[:-1, 0].min() < 0.
                or (predicted[self.stop_tick:, 3] != 0.).any() or shifted[-1, 0] > 0.):
            self.approach_counts["passage_absolute_recheck_failed"] += 1
            return None
        baseline_span = self.steps + 1
        kept_span = int(checked_prefix_lengths(margins[:-1].min(axis=1)[:, None])[0])
        fallback = label == "static_backup_dynamic_uncertified" and not pack["valid"].any()
        if fallback:
            checked = self.adjusted(pack["path"][:, original:original + 1], belief.tick).min(axis=2)
            baseline_span = int(checked_prefix_lengths(checked)[0])
        if margins[:-1].min() >= 0.:
            chosen = predicted, shifted, margins
        elif fallback and kept_span >= baseline_span and margins[:9].min() >= 0.:
            chosen = predicted, shifted, margins
        else:
            # Keep the first input, but find a new stop that passes the same
            # original checks at this boundary or preserves its fallback span.
            if ExecutionRecoveryFilter.room(self) <= 0.:
                return None
            paths, inputs = passage_rollouts(self.island, state, previous, self.cfg, self.steps,
                                             self.stop_tick, first=shifted[0])
            adjusted = self.margins(paths)
            stopped = (paths[self.stop_tick:, :, 3] == 0.).all(axis=0) & (inputs[-1, :, 0] <= 0.)
            spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
            checked = stopped & (adjusted[:-1, :, :].min(axis=(0, 2)) >= 0.)
            if fallback and not checked.any():
                checked = (stopped & (adjusted[:-1, :, 0].min(axis=0) >= 0.)
                           & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (spans >= baseline_span))
                if checked.any():
                    checked &= spans == spans[checked].max()
            if not checked.any():
                self.approach_counts["passage_new_tail_rejected"] += 1
                self.recovery_event = dict(selected=False, kind="passage_renewal_rejected", plan_origin=origin,
                                           planned_input=shifted[0], baseline_span=baseline_span,
                                           retained_span=kept_span, best_sampled_span=int(spans.max()),
                                           required_fallback=fallback, state=state.copy(),
                                           previous=previous.copy(), original_input=pack["controls"][0, original])
                return None
            terminal = paths[-1, :, :2] @ self.island.direction
            k = int(np.argmax(np.where(checked, terminal, -np.inf)))
            chosen = paths[:, k], inputs[:, k], adjusted[:, k]
        if ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return None
        self.passage = lease
        return self.accept(pack, original, *chosen, "passage_renewed", baseline_span=baseline_span)

    def accept(self, pack, original, path, controls, margins, kind, baseline_span=None):
        _, previous = self.application
        terminal = float(self.terminal_margin(path[-1:, :2])[0][0])
        strict = bool(margins[:-1].min() >= 0.)
        invariant = strict and terminal >= 0.
        chosen = ExecutionRecoveryFilter.append_choice(self, pack, path, controls, margins, terminal,
                                                       invariant, previous, finite=strict)
        span = int(checked_prefix_lengths(margins[:-1].min(axis=1)[:, None])[0])
        self.approach_counts[kind] += 1
        self.recovery_event = dict(selected=True, kind=kind, plan_origin=self.passage[0],
                                   new_input=controls[0], original_input=pack["controls"][0, original],
                                   baseline_span=baseline_span, selected_span=span,
                                   full_margin_m=float(margins[:-1].min()),
                                   terminal_m=float(path[-1, :2] @ self.island.direction))
        return chosen, "invariant" if invariant else "finite_only" if strict else "static_backup_dynamic_uncertified"
