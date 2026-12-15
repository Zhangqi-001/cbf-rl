"""Prepare a hypothesized corridor exit while the default controller yields."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.stage2.safety import VehicleFilter
from src.stage2b.motion import move_batch
from src.stage3c.occupancy import AbsoluteOccupancy
from src.stage3c.safety import BackupFilter

from .corridor_entry import CorridorEntryFilter
from .corridor_staging import CorridorStagingFilter
from .corridor_window import CorridorWindowFilter, observation_bank, propose_prefix


_PLANNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="corridor-plan")
_PROCESS_PLANNER = None


def warm_projection_worker():
    """Start the local planning process before the controller begins cycling."""
    global _PROCESS_PLANNER
    if _PROCESS_PLANNER is None:
        _PROCESS_PLANNER = ProcessPoolExecutor(max_workers=1)
        _PROCESS_PLANNER.submit(perf_counter).result()


def shutdown_projection_worker():
    """Release the worker after the serial simulator has finished."""
    global _PROCESS_PLANNER
    if _PROCESS_PLANNER is not None:
        _PROCESS_PLANNER.shutdown(cancel_futures=True)
        _PROCESS_PLANNER = None


class ProjectionView:
    """Serializable geometry, observed support hypothesis and vehicle state."""

    bounds = VehicleFilter.bounds
    staged_rollouts = CorridorStagingFilter.staged_rollouts
    adjusted = BackupFilter.adjusted
    static_margin = BackupFilter.static_margin

    def __init__(self, shield, tick, support):
        keys = ("dt", "vmax", "amin", "amax", "kmax", "a_rate", "k_rate", "target_period_steps",
                "target_max_turn_deg", "target_radius", "initial_cell_radius", "target_grid", "safety_margin")
        self.cfg = {key: shield.cfg[key] for key in keys}
        self.island = shield.island
        self.median_side = shield.median_side
        self.radius = shield.radius
        self.map = shield.map
        self.approach = shield.approach
        self.steps, self.stop_tick, self.brake_tick = shield.steps, shield.stop_tick, shield.brake_tick
        self.application = (parked_origin(shield), np.zeros(2))
        self.legal_support = SimpleNamespace(tick=tick, active=support.copy(), graph=shield.legal_support.graph)
        self.occupancy = None


def possible_launch(shield):
    """Find a release view along an allowed outward graph continuation."""
    belief, portal, cfg = shield.legal_support, shield.island, shield.cfg
    graph = belief.graph
    period = cfg["target_period_steps"]
    turn = np.deg2rad(cfg["target_max_turn_deg"])
    displacement = graph.ends - graph.starts
    outward = (displacement @ portal.normal > 1e-8) & (np.abs(displacement @ portal.direction) < 1e-8)
    stationary = np.all(displacement == 0., axis=1)
    clearance = (portal.lanes[-1] + shield.radius + cfg["safety_margin"] + .5 * cfg["vmax"] * cfg["dt"]
                 + cfg["target_radius"] + cfg["initial_cell_radius"])
    support = belief.active
    tick = belief.tick - belief.tick % period
    visited = set()
    while len(support):
        key = tuple(support)
        if key in visited:
            return None
        visited.add(key)
        outgoing = graph.turn_successors(support, turn)
        retreat = outgoing[outward[outgoing]]
        if len(retreat) and (graph.starts[outgoing] @ portal.normal >= clearance).all():
            return tick + period + 1, outgoing
        support = retreat if len(retreat) else outgoing[stationary[outgoing]]
        tick += period
    return None


def parked_origin(shield):
    """Predict the rest pose of the rate-limited holding servo for planning."""
    state, _ = shield.application
    result = state.copy()
    # The existing zero-speed servo applies -1.8*v before rate saturation.
    # Integrate its geometric decay and leave the actual state to revalidation.
    step = shield.cfg["dt"]
    speed = 1. - 1.8 * step
    distance = state[3] * step * (1. + speed) / (2. * (1. - speed))
    result[:2] += distance * np.array([np.cos(state[2]), np.sin(state[2])])
    result[3] = 0.
    return result


def prepare_window(snapshot, width):
    if snapshot.occupancy is None:
        snapshot.occupancy = AbsoluteOccupancy(snapshot.legal_support.graph, snapshot.cfg)
    prefix = propose_prefix(snapshot, "finite_only", snapshot.steps + 1, width=width, compact_exit=True)
    if prefix is None or not prefix.crossed:
        return prefix, None, perf_counter()
    previous = np.vstack((prefix.previous, prefix.inputs[:-1]))
    _, controls = observation_bank(snapshot, prefix.states[:-1], previous)
    error = np.abs(controls - prefix.stop_inputs.transpose(1, 0, 2)[:, :, None]).max(axis=(0, 3))
    branch = np.where((error <= 1e-8).any(axis=1), error.argmin(axis=1), -1)
    return prefix, branch, perf_counter()


class AsyncCorridorWindowFilter(CorridorWindowFilter):
    """Select completed proposals without waiting for speculative compute."""

    window_width = 24
    compact_exit = True
    use_planning_process = False

    def __init__(self, *args):
        super().__init__(*args)
        self.pending_window = None
        self.window_sources = None
        self.window_requested = None
        self.window_status_reported = False

    def start_window(self, schedule):
        tick, support = schedule
        snapshot = ProjectionView(self, tick, support)
        planner = _PROCESS_PLANNER if self.use_planning_process else _PLANNER
        if planner is None:
            return
        self.window_requested = self.planning_time(self.legal_support.tick)
        self.pending_window = planner.submit(prepare_window, snapshot, self.window_width)
        self.window_events.append(dict(status="submitted", tick=self.legal_support.tick, predicted_launch=tick,
                                       initial_state=snapshot.application[0], predicted_support=support))

    def planning_time(self, tick):
        return perf_counter()

    def window_available(self, tick):
        return self.pending_window.done()

    def window_result(self):
        return self.pending_window.result()

    def take_window(self, tick):
        future = self.pending_window
        if future is None or not self.window_available(tick):
            if self.entry_release_tick == tick:
                event = "not_submitted" if future is None else "not_ready"
                elapsed = (None if self.window_requested is None
                           else 1000. * (self.planning_time(tick) - self.window_requested))
                self.window_events.append(dict(status=event, tick=tick, elapsed_ms=elapsed))
            return
        try:
            prefix, sources, finished = self.window_result()
        except Exception as exc:
            self.window_events.append(dict(status="planning_error", tick=tick, error=str(exc)))
            self.pending_window = None
            return
        if not self.window_status_reported:
            self.window_status_reported = True
            self.window_events.append(dict(status="computed", tick=tick,
                                           crossed=bool(prefix is not None and prefix.crossed),
                                           elapsed_ms=1000. * (finished - self.window_requested),
                                           work_ms=None if prefix is None else prefix.work_ms))
        if prefix is None or not prefix.crossed:
            self.window_events.append(dict(status="no_crossing", tick=tick,
                                           work_ms=None if prefix is None else prefix.work_ms))
            self.pending_window = None
            return
        phase = self.cfg["target_period_steps"]
        start = self.entry_release_tick
        step = tick - start
        aligned = (start % phase == prefix.tick % phase and 0 <= step < len(prefix.inputs)
                   and np.array_equal(self.legal_support.active, prefix.supports[step]))
        if not aligned:
            if self.entry_release_tick == tick:
                self.window_events.append(dict(status="different_support", tick=tick,
                                               support=self.legal_support.active.copy()))
            return
        self.window_prefix = replace(prefix, tick=start)
        self.window_sources = sources
        self.pending_window = None
        now = self.planning_time(tick)
        self.window_events.append(dict(status="ready", tick=tick, first_step=step, work_ms=prefix.work_ms,
                                       elapsed_ms=1000. * (now - self.window_requested),
                                       ready_before_ms=1000. * (now - finished)))

    def window_step(self, prefix, tick):
        if prefix is None or not prefix.crossed or not prefix.tick <= tick < prefix.tick + len(prefix.inputs):
            return None
        step = tick - prefix.tick
        if not np.array_equal(self.legal_support.active, prefix.supports[step]):
            return None
        return step

    def recheck_window(self, pack, original, tier, span, tick, step, rebound=None):
        state, previous = self.application
        source = self.window_sources[step]
        if source >= 0:
            paths, controls = observation_bank(self, state[None], previous[None])
            rebound = paths[:, 0, source], controls[:, 0, source]
        else:
            # Build the stop at the actual application state and from the last
            # applied command. The current shield decides whether to keep it.
            paths = np.empty((self.steps + 1, 4))
            controls = np.empty((self.steps, 2))
            paths[0] = state
            cfg, last = self.cfg, previous
            for index, action in enumerate(self.window_prefix.stop_inputs[step]):
                last = np.clip(action, *self.bounds(last))
                paths[index + 1] = move_batch(paths[index], last, cfg["dt"], cfg["vmax"])
                controls[index] = last
            rebound = paths, controls
        return super().recheck_window(pack, original, tier, span, tick, step, rebound)

    def align_entry(self, pack, original, tier, next_switch):
        tick = self.legal_support.tick
        if self.window_prefix is None:
            self.take_window(tick)
        if self.window_prefix is None:
            return CorridorEntryFilter.align_entry(self, pack, original, tier, next_switch)
        self.window_attempt = self.entry_release_tick
        return super().align_entry(pack, original, tier, next_switch)

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if (self.window_requested is not None or self.entry_release_tick is not None or self.island is None
                or self.approach is None or not self.occupied_channel or self.application[0][3] > .04
                or not self.legal_support.last_update["detection"]):
            return original, tier
        schedule = possible_launch(self)
        if schedule is not None:
            self.start_window(schedule)
        return original, tier
