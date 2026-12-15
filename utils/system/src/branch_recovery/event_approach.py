"""Approach feedback that can change when a legal motion reading arrives."""

from hashlib import sha256

import numpy as np

from src.stage2b.motion import move_batch

from .approach_learning import APPROACH_MODE, ApproachEnv, ApproachFilter
from .approach_reading import ReadingApproachEnv
from .corridor_async import AsyncCorridorWindowFilter, ProjectionView, prepare_window
from .corridor_pace import CorridorPaceFilter


EARLY_MODE = APPROACH_MODE + 1
BANK_MODE = EARLY_MODE + 1
# Eight map features from Approach.features and nine measurements in features().
GEOMETRY_FEATURES = 17


class EventApproachFilter(ApproachFilter):
    def select(self, pack, nominal):
        if self.motion is None or self.motion[1][0] != BANK_MODE:
            return super().select(pack, nominal)
        incumbent, tier = CorridorPaceFilter.select(self, pack, self.approach_backup)
        if self.passing:
            return incumbent, tier
        invariant = pack["invariant_valid"]
        checked = invariant if invariant.any() else pack["valid"]
        moving = checked & pack["moving"] & pack["static_valid"]
        moving &= (pack["margin"] >= 0.) & np.isfinite(pack["route"])
        indices = np.flatnonzero(moving)
        if not len(indices):
            return incumbent, tier

        frame, option = self.motion
        offset = min(self.cfg["target_period_steps"], self.stop_tick)
        poses = pack["path"][offset, indices, :2]
        distance = self.navigator.distance(poses)
        reachable = np.isfinite(distance)
        if not reachable.any():
            return incumbent, tier
        indices, poses, distance = indices[reachable], poses[reachable], distance[reachable]
        # Compare progress by the next reading with the ability to reach a
        # useful, fully checked stop. The margin is measured in metres too.
        pace_weight = (float(option[1]) + 1.) / 2.
        cost = pace_weight * distance + (1. - pace_weight) * pack["route"][indices]
        body_width = self.cfg["vehicle_width"]
        reserve = np.minimum(pack["margin"][indices], body_width)
        center_deviation = np.abs((poses - frame.origin) @ frame.outward)
        cost += abs(float(option[2])) * (center_deviation - reserve)
        chosen = int(indices[np.argmin(cost)])
        return chosen, "invariant" if invariant[chosen] else "finite_only"

    def preserve_feedback(self):
        early = self.motion[1][0] == EARLY_MODE
        return (not early or self.cfg.get("early_route_pacing")) and super().preserve_feedback()

    def motion_input(self, frame, state, option):
        if option[0] == EARLY_MODE:
            if self.cfg.get("early_route_pacing"):
                flat = state.reshape(-1, 4)
                cap = self.cfg["vmax"] * (.58 + .30 * option[1])
                commands = self.navigator.actions(flat, np.full(len(flat), cap))
                return commands.reshape(*state.shape[:-1], 2)
            return frame.desired(state, option, self.cfg)
        return super().motion_input(frame, state, option)


class EventWindowFilter(EventApproachFilter, AsyncCorridorWindowFilter):
    """Use the same live-checked process planner for every evaluation arm."""

    use_planning_process = True


class ReplayWindowFilter(EventWindowFilter):
    """Generate the same plan offline and replay its completion on a fixed clock."""

    unbounded_planning_diagnostic = True

    def planning_time(self, tick):
        return tick * self.cfg["window_replay_cycle_ms"] / 1000.

    def start_window(self, schedule):
        tick, support = schedule
        snapshot = ProjectionView(self, tick, support)
        prefix, sources, _ = prepare_window(snapshot, self.window_width)
        self.window_requested = self.planning_time(self.legal_support.tick)
        finished = self.window_requested + self.cfg["window_replay_service_ms"] / 1000.
        self.pending_window = prefix, sources, finished
        self.window_events.append(dict(status="submitted", tick=self.legal_support.tick, predicted_launch=tick,
                                       initial_state=snapshot.application[0], predicted_support=support))

    def window_available(self, tick):
        return self.planning_time(tick) >= self.pending_window[2]

    def window_result(self):
        return self.pending_window


class EventApproachEnv(ReadingApproachEnv):
    approach_modes = (APPROACH_MODE, EARLY_MODE)

    def reset(self, **kwargs):
        self.early_closed = False
        return super().reset(**kwargs)

    def before_reading(self, state):
        return not self.belief.detected_ever and self.preparing(state)

    def preparing(self, state):
        legal_phase = self.cfg.get("prepare_through_ambiguity", False) or not self.belief.detected_ever
        return (not self.early_closed and legal_phase and self.tick < self.cfg["early_end_tick"]
                and ApproachEnv.approach_available(self, state))

    def motion_available(self, option, state):
        if option[0] == EARLY_MODE:
            return self.preparing(state)
        return super().motion_available(option, state)


class CheckedBankEnv(EventApproachEnv):
    approach_modes = (*EventApproachEnv.approach_modes, BANK_MODE)


def motion_support(env):
    """Express currently permitted movement in the task's coordinate frame."""
    belief = env.belief
    edges = belief.active
    delta = belief.graph.ends[edges] - belief.graph.starts[edges]
    return delta @ env.approach_frame.outward


def readable_motion(env):
    """Require a follow-up detection and agreement on lateral motion."""
    if (env.first_reveal is None or env.tick <= round(env.first_reveal / env.cfg["dt"])
            or not env.belief.last_update["detection"] or not env.approach_available(env.ego)):
        return False
    direction = np.sign(np.round(motion_support(env), 8))
    return bool(len(direction) and np.all(direction == direction[0]))


def risk_window(env):
    """Return whether the legal edge support has reached the crossing band."""
    frame, cfg = env.approach_frame, env.cfg
    belief = env.belief
    starts = belief.graph.starts[belief.active]
    lateral = np.abs((starts - frame.origin) @ frame.outward)
    width = (env.safety.radius + cfg["target_radius"] + cfg["initial_cell_radius"]
             + cfg["safety_margin"] + cfg["target_grid"])
    return bool(len(lateral) and (lateral <= width).all())


def at_approach_frontier(env):
    """Open the first choice at a control boundary upstream of the stop limit."""
    frame, cfg = env.approach_frame, env.cfg
    if frame.conflict <= 1.5 or not len(env.belief.active):
        return True
    dt = cfg["dt"]
    state = move_batch(env.ego, env.committed, dt, cfg["vmax"])
    along = (state[:2] - frame.origin) @ frame.forward
    clearance = frame.conflict - along - env.safety.radius - cfg["safety_margin"]
    speed, acceleration = float(state[3]), float(env.committed[0])
    brake_distance = 0.
    while speed > 0.:
        acceleration = max(cfg["amin"], acceleration - cfg["a_rate"] * dt)
        following = np.clip(speed + acceleration * dt, 0., cfg["vmax"])
        brake_distance += .5 * (speed + following) * dt
        speed = following
    # Keep room for an incumbent request and one complete observation window.
    lead = (cfg["max_option_ticks"] + cfg["target_period_steps"]) * dt
    lead += env.delay_estimate_ms / 1000.
    return clearance <= brake_distance + float(state[3]) * lead


def features(experiment, env, history):
    frame = env.approach_frame
    position = env.ego[:2] - frame.origin
    edge_motion = motion_support(env)
    support = env.belief.future(0.)
    distances = np.linalg.norm(support - env.ego[:2], axis=1)
    sensing = np.array([
        (position @ frame.forward - frame.conflict) / 10.,
        position @ frame.outward,
        env.ego[3] / env.cfg["vmax"],
        np.sin(env.ego[2]), np.cos(env.ego[2]),
        np.mean(edge_motion > 1.e-8) if len(edge_motion) else 0.,
        np.mean(edge_motion < -1.e-8) if len(edge_motion) else 0.,
        min(1., float(distances.min()) / 10.) if len(distances) else 1.,
        env.tick % env.cfg["target_period_steps"] / env.cfg["target_period_steps"],
    ], dtype=np.float32)
    return np.concatenate((experiment.feature(env, history), sensing))


def legal_context(env, history):
    """Identify equivalent decisions using only observations and queue information."""
    packet = env.queued_packet
    queued = packet["option"] if packet is not None else env.active_option
    pending = np.asarray([[p["submitted_s"], *p["option"]] for p in env.pending_requests], dtype=np.float64)
    digest = sha256()
    inputs = (history, env.ego, env.committed, queued, pending, env.belief.active)
    requests = [p for p in (env.active_packet, packet, *env.pending_requests)
                if p is not None and "fallback_option" in p]
    if requests:
        inputs += (np.asarray([[p["submitted_s"], *p["fallback_option"]] for p in requests]),)
    if env.interrupted_request is not None:
        action, _, elapsed = env.interrupted_request
        inputs += (np.r_[action, elapsed],)
    for item in inputs:
        values = np.ascontiguousarray(item)
        digest.update(repr(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()
