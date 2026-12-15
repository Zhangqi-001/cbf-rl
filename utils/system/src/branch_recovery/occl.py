"""Event decisions on revocable corridor plans; the actuator queue stays native."""

from dataclasses import replace
from math import ceil
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.stage2b.motion import move_batch

from . import corridor_async as planner
from .eacr import EACREnv
from .eacr_window_guard import ProtectedReplayFilter, ProtectedWallFilter
from .execution_recovery import ExecutionRecoveryFilter
from .visibility_fallback import checked_prefix_lengths


KEEP, REFRESH, REVOKE = range(3)
ACTIONS = ("keep", "refresh", "revoke")


def prepare_refresh(view, width):
    """Reuse the original search; keep a checked recourse segment if it falls short."""
    prefix, sources, _ = planner.prepare_window(view, width)
    if prefix is not None and not prefix.crossed:
        period = view.cfg["target_period_steps"]
        travel = (prefix.states[-1, :2] - prefix.states[0, :2]) @ view.island.direction
        if len(prefix.inputs) < period or travel <= .15 or not prefix.full.any():
            prefix = None
        else:
            # Non-native tails are rebound and checked by the same live method.
            sources = np.full(len(prefix.inputs), -1, dtype=int)
    return prefix, sources, perf_counter()


def boundary_schedule(env, nominal):
    """Do not spend a full planner cycle forecasting an already expired phase."""
    shield, cfg = env.safety, env.cfg
    period = cfg["target_period_steps"]
    now = shield.planning_time(env.tick)
    cycle_ms = cfg.get("window_replay_cycle_ms")
    # The online estimator is a declared nominal service envelope, not the
    # simulated completion timestamp of an unacknowledged job.
    if cycle_ms is None:
        cycle_ms = 25.55
        service_ms = 1300.
    else:
        service_ms = cfg["window_replay_service_ms"]
    busy_ms = max(0., ((shield.worker_until or now) - now) * 1000.) if cfg.get(
        "window_replay_service_ms") is not None else (
            service_ms if shield.pending_window is not None and not shield.pending_window.done() else 0.)
    estimated_ready = env.tick + ceil((busy_ms + service_ms) / cycle_ms)
    # A pending release with enough lead can reuse the nominal legal support.
    # Otherwise keep the current hypothesis for another *possible* phase
    # opening, only while live support confirms the plan at that phase.
    tick, support = nominal
    if estimated_ready > tick:
        tick += ceil((estimated_ready - tick) / period) * period
    return int(tick), support


class WindowCommitment:
    """Manage only proposals and future rechecks, never the checked remainder."""

    def __init__(self, *args):
        super().__init__(*args)
        self.intent_events = []
        self.origin = None
        self.refresh_job = None
        self.refreshes = 0
        self.disabled_intent = False
        self.plan_generation = 0
        self.worker_until = None
        self.last_live_tick = None
        self.last_rejection_tick = None
        self.last_dispatched_tick = None
        self.refreshed_prefix = None
        self.provisional_refresh = None

    def start_window(self, schedule):
        super().start_window(schedule)
        if self.pending_window is not None:
            tick, _ = schedule
            self.origin = (self.legal_support.tick, tick, planner.parked_origin(self))
            if self.unbounded_planning_diagnostic:
                self.worker_until = self.pending_window[-1]

    def record_intent(self, env_tick, action, schedule):
        self.intent_events.append(dict(tick=env_tick, event=ACTIONS[action],
                                       generation=self.plan_generation,
                                       predicted_launch=schedule[0] if schedule is not None else None))
        if action == REVOKE:
            # Forget this proposal and suppress new checks of its future
            # references. Already dispatched controls and certificate tails
            # stay available to the original deadline recovery.
            for job in (self.pending_window, self.refresh_job):
                if hasattr(job, "cancel"):
                    job.cancel()
            self.pending_window = self.refresh_job = self.window_prefix = self.window_sources = None
            self.refreshed_prefix = None
            self.disabled_intent = True

    def start_refresh(self, env, schedule):
        launch, support = boundary_schedule(env, schedule)
        cfg = self.cfg
        pose = move_batch(env.ego, env.committed, cfg["dt"], cfg["vmax"])
        # The head is already irrevocable. Use the native hold projection
        # where the entry controller is still holding; otherwise use only an
        # acknowledged checked continuation as a forecast, never as a command.
        view = planner.ProjectionView(self, launch, support)
        previous = env.committed.copy()
        if self.entry_release_tick is None and not self.passing:
            stopped = SimpleNamespace(application=(pose, previous), cfg=cfg)
            pose, previous = planner.parked_origin(stopped), np.zeros(2)
        else:
            remainder = env.checked_remainder
            if remainder is not None and remainder.tick == env.tick:
                steps = min(max(0, launch - env.tick - 1), len(remainder.controls) - 1)
                for control in remainder.controls[1:steps + 1]:
                    pose = move_batch(pose, control, cfg["dt"], cfg["vmax"])
                    previous = control
        view.application = pose, previous
        now = self.planning_time(env.tick)
        if self.unbounded_planning_diagnostic:
            result = prepare_refresh(view, self.window_width)
            self.worker_until = max(now, self.worker_until or now) + cfg["window_replay_service_ms"] / 1000.
            self.refresh_job = result[:2] + (self.worker_until,)
        else:
            self.refresh_job = planner._PROCESS_PLANNER.submit(prepare_refresh, view, self.window_width)
        self.refreshes += 1
        self.intent_events[-1].update(scheduled_launch=launch, projected_pose=pose.copy(), previous=previous.copy(),
                                      support=support.copy())

    def refresh_ready(self, tick):
        job = self.refresh_job
        if job is None:
            return False
        return self.planning_time(tick) >= job[2] if self.unbounded_planning_diagnostic else job.done()

    def window_step(self, prefix, tick):
        if prefix is not None and prefix is self.refreshed_prefix and not prefix.crossed:
            step = tick - prefix.tick
            if (0 <= step < len(prefix.inputs) and prefix.full[step]
                    and np.array_equal(self.legal_support.active, prefix.supports[step])):
                return step
            return None
        return super().window_step(prefix, tick)

    def consider_refresh(self, pack, incumbent, tier):
        tick = self.legal_support.tick
        if (self.entry_release_tick is None or not self.refresh_ready(tick) or tier not in {
                "invariant", "finite_only", "static_backup_dynamic_uncertified"}):
            return incumbent, tier
        if not self.unbounded_planning_diagnostic and perf_counter() + .006 >= self.window_deadline:
            return incumbent, tier
        job = self.refresh_job
        try:
            prefix, sources, finished = job if self.unbounded_planning_diagnostic else job.result()
        except Exception as error:
            self.refresh_job = None
            self.intent_events.append(dict(tick=tick, event="refresh_failed", reason=str(error)))
            return incumbent, tier
        if prefix is None:
            self.intent_events.append(dict(tick=tick, event="refresh_no_crossing"))
            self.refresh_job = None
            return incumbent, tier
        phase = self.cfg["target_period_steps"]
        # The original release provides a minimum legal boundary. A later
        # launch is usable only at the same observed phase and support.
        start = max(self.entry_release_tick, prefix.tick)
        start += (prefix.tick - start) % phase
        step = tick - start
        if step >= len(prefix.inputs):
            self.refresh_job = None
            self.intent_events.append(dict(tick=tick, event="refresh_expired"))
            return incumbent, tier
        if (self.application[0][:2] @ self.island.direction >= self.island.exit + self.radius
                or step < 0 or (not prefix.crossed and not prefix.full[step])
                or not np.array_equal(self.legal_support.active, prefix.supports[step])):
            return incumbent, tier
        span = self.incumbent_span(pack, incumbent, tick)
        proposed = replace(prefix, tick=start)
        prior = self.window_prefix, self.window_sources, self.recovery_event
        self.window_prefix, self.window_sources = proposed, sources
        try:
            check = super().recheck_window if prefix.crossed else self.recheck_partial
            choice, label = check(pack, incumbent, tier, span, tick, step)
            admitted = (choice != incumbent or self.recovery_event is not prior[2]) and (
                self.recovery_event or {}).get("kind") == "corridor_window"
            if admitted and (prefix.crossed or bool(pack["valid"][choice])):
                event = self.recovery_event
                event["intent_generation"] = self.plan_generation + 1
                event["refreshed"] = True
                self.provisional_refresh = (proposed, sources, event, finished, step)
                return choice, label
            self.recovery_event = prior[2]
        finally:
            self.window_prefix, self.window_sources = prior[:2]
        return incumbent, tier

    def incumbent_span(self, pack, index, tick):
        margin = self.adjusted(pack["path"][:, index:index + 1], tick).min(axis=2)
        return int(checked_prefix_lengths(margin)[0])

    def recheck_partial(self, pack, original, tier, span, tick, step):
        # Test the rebound before allowing the native plan to touch the bank.
        path, controls = self.window_prefix.stop_states[step].copy(), self.window_prefix.stop_inputs[step].copy()
        state, previous = self.application
        path[0] = state
        for i, command in enumerate(controls):
            previous = np.clip(command, *self.bounds(previous))
            controls[i] = previous
            path[i + 1] = move_batch(path[i], previous, self.cfg["dt"], self.cfg["vmax"])
        full, _, _, _ = ExecutionRecoveryFilter.inspect(self, path[:, None], controls[:, None], tick)
        if not full[0]:
            return original, tier
        # Call the original checker with the actual rebound. Its normal
        # invariant priority still applies, and no rejected tail enters the bank.
        from .corridor_window import CorridorWindowFilter
        return CorridorWindowFilter.recheck_window(self, pack, original, tier, span, tick, step,
                                                   rebound=(path, controls))

    def select(self, pack, nominal):
        self.provisional_refresh = None
        chosen, tier = super().select(pack, nominal)
        if self.refresh_job is not None:
            return self.consider_refresh(pack, chosen, tier)
        return chosen, tier

    def recheck_window(self, pack, original, tier, span, tick, step, rebound=None):
        before = self.recovery_event
        if self.window_prefix is self.refreshed_prefix and not self.window_prefix.crossed:
            choice = self.recheck_partial(pack, original, tier, span, tick, step)
        else:
            choice = super().recheck_window(pack, original, tier, span, tick, step, rebound)
        if self.recovery_event is not before and (self.recovery_event or {}).get("kind") == "corridor_window":
            self.last_live_tick = tick
            self.recovery_event["intent_generation"] = self.plan_generation
        else:
            self.last_rejection_tick = tick
        return choice

    def finish_dispatch(self, env):
        row = env.execution_trace[-1]
        event = (row["checked_at_next_boundary"] or {}).get("execution_recovery") or {}
        if row["executor_miss"] or event.get("kind") != "corridor_window":
            return
        tick = env.tick
        self.last_dispatched_tick = tick
        if self.provisional_refresh is None or not event.get("refreshed"):
            return
        prefix, sources, _, finished, step = self.provisional_refresh
        self.window_prefix = self.refreshed_prefix = prefix
        self.window_sources = sources
        self.refresh_job = self.pending_window = self.provisional_refresh = None
        self.plan_generation += 1
        self.intent_events.append(dict(tick=tick, event="refresh_dispatched", origin=prefix.tick,
                                       step=step, generation=self.plan_generation, crossed=prefix.crossed,
                                       work_ms=prefix.work_ms,
                                       ready_before_ms=1000. * (self.planning_time(tick) - finished)))


class CommitmentReplayFilter(WindowCommitment, ProtectedReplayFilter):
    pass


class CommitmentWallFilter(WindowCommitment, ProtectedWallFilter):
    pass


class CommitmentEnv(EACREnv):
    def advance(self):
        values = super().advance()
        began = perf_counter()
        self.safety.finish_dispatch(self)
        self.token_ms += 1000. * (perf_counter() - began)
        return values


def event_view(env):
    """Event and action mask derived from the latest legal reading at the controller."""
    shield, belief = env.safety, env.belief
    if shield.origin is None or shield.disabled_intent or not belief.detected_ever or not len(belief.active):
        return None
    tick, cfg, portal = env.tick, env.cfg, shield.island
    period = cfg["target_period_steps"]
    if (env.ego[:2] @ portal.direction >= portal.exit + shield.radius
            or tick >= cfg["max_steps"] - shield.stop_tick or shield.refresh_job is not None):
        return None
    prefix = shield.window_prefix
    waiting = shield.pending_window is not None
    if prefix is not None and (prefix.crossed or prefix is shield.refreshed_prefix):
        if tick >= prefix.tick + len(prefix.inputs):
            return None
        stage = "active"
    elif waiting:
        stage = "pending"
    else:
        stage = "unavailable"
        if shield.entry_release_tick is not None and tick >= shield.entry_release_tick + 2 * period:
            return None
    if tick >= shield.origin[1] + 10 * period and stage == "unavailable":
        return None
    edges = belief.active
    if not belief.last_update["detection"] or tick % period != 1:
        # A native acceptance or failure can also create a decision boundary.
        if stage == "pending" or not belief.last_update["detection"]:
            return None
        latest = shield.last_dispatched_tick if stage == "active" else next(
            (r["tick"] for r in reversed(shield.window_events[-3:]) if r["status"] == "no_crossing"), None)
        if tick != latest:
            return None
    delta = (belief.graph.ends[edges] - belief.graph.starts[edges]) @ portal.normal
    scale = cfg["target_grid"]
    motion = np.array([(delta < -1.e-8).mean(), (abs(delta) <= 1.e-8).mean(), (delta > 1.e-8).mean()])
    view = SimpleNamespace(legal_support=belief, island=portal, cfg=cfg, radius=shield.radius)
    schedule = None if shield.refreshes else planner.possible_launch(view)
    # Keeping is always defined. Revocation of an already failed proposal
    # has no physical authority and is masked.
    allowed = [True, schedule is not None, waiting or stage == "active"]
    if not any(allowed[1:]):
        return None
    return dict(tick=tick, stage=stage, motion=motion, schedule=schedule, allowed=allowed,
                edge_count=len(edges), support_distance=float(np.min(
                    (belief.graph.starts[edges] - env.ego[:2]) @ portal.normal)) / scale)


def decision_features(env, event):
    """Observation and execution groups kept separate for a matched ablation."""
    s, cfg = env.safety, env.cfg
    tick, period, portal = env.tick, cfg["target_period_steps"], s.island
    position = env.ego[:2]
    phase = 2. * np.pi * (tick % period) / period
    normal_offset = (position @ portal.normal - portal.lanes[0])
    common = np.r_[
        event["motion"], min(1., event["edge_count"] / 16.),
        np.clip(event["support_distance"] / 6., -1., 1.),
        (portal.entry - position @ portal.direction) / 6.,
        (portal.exit - position @ portal.direction) / 8.,
        normal_offset, env.ego[3] / cfg["vmax"], np.sin(phase), np.cos(phase),
        tick / cfg["max_steps"]]
    predicted = move_batch(env.ego, env.committed, cfg["dt"], cfg["vmax"])
    last_ack = env.active_ticks / cfg["max_option_ticks"]
    queued = env.queued_packet
    clock = cfg["dt"] * 1000.
    arrival = env.delay_estimate_ms
    activation = 1 + max(0, ceil((arrival - max(0., cfg["executor_budget_ms"] -
                                                   max(env.last_filter_ms, 20.))) / clock))
    origin_tick, launch, origin_pose = s.origin
    prefix = s.window_prefix
    plan_left = max(0, prefix.tick + len(prefix.inputs) - tick) if prefix is not None else 0
    remainder = env.checked_remainder
    age = ((tick * cfg["dt"] - env.pending_requests[-1]["submitted_s"]) / .3
           if env.pending_requests else 0.)
    stage = event["stage"]
    execution = np.r_[
        env.committed / [max(-cfg["amin"], cfg["amax"]), cfg["kmax"]],
        (predicted[:2] - position) @ portal.direction / (cfg["dt"] * cfg["vmax"]),
        predicted[3] / cfg["vmax"],
        bool(queued is not None and queued is not env.active_packet),
        min(1., len(env.pending_requests) / cfg["queue_slots"]), min(1., age),
        min(1., last_ack), arrival / cfg["max_delay_ms"], activation / 4.,
        env.last_effective_ms / 400., env.last_chain_ms / cfg["executor_budget_ms"],
        (tick - origin_tick) / (5 * period), (launch - tick) / (5 * period),
        (position - origin_pose[:2]) @ portal.direction / 3.,
        (position - origin_pose[:2]) @ portal.normal,
        stage == "pending", stage == "active", stage == "unavailable",
        plan_left / (4 * period),
        remainder is not None and remainder.prefix_samples is None,
        remainder is not None and remainder.prefix_samples is not None,
        (tick - s.last_dispatched_tick) / period if s.last_dispatched_tick is not None else 2.,
        (tick - s.last_rejection_tick) / period if s.last_rejection_tick is not None else 2.]
    return tuple(np.clip(x, -2., 2.).astype(np.float32) for x in (common, execution))


def apply_decision(env, event, action):
    if not event["allowed"][action]:
        raise ValueError("Masked commitment decision.")
    shield = env.safety
    record = action != KEEP
    if record:
        # The optional planner receives a separate projection. Assert that
        # all live actuator controls and the native request queue are intact.
        head, packets = env.committed.copy(), tuple(id(p) for p in env.pending_requests)
        committed = env.queued_packet, env.active_packet, env.checked_remainder
        shield.record_intent(env.tick, action, event["schedule"])
        if action == REFRESH:
            shield.start_refresh(env, event["schedule"])
        assert np.array_equal(head, env.committed) and packets == tuple(id(p) for p in env.pending_requests)
        assert all(before is after for before, after in zip(
            committed, (env.queued_packet, env.active_packet, env.checked_remainder), strict=True))
