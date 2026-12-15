"""Delayed closed-loop options on the existing vehicle, sensing and shield.

Request transport delay, boundary admission and the committed actuator tick
are separate. The local shield schedules the next tick from a causal forecast.
"""

from collections import deque
from time import perf_counter

import numpy as np

from src.stage3a.env import RecoveryEnv
from src.stage3d.safety import DynamicTerminalFilter
from src.unstructured_v1.env import OcclusionEnv
from src.unstructured_v1.geometry import scene as original_scene
from src.stage2b.motion import move_batch
from src.stage3e.execution import propagated
from .common import MOBILITY_FEATURES
from .recourse_features import RECOURSE_FEATURES, summarize_recourse
from .validation import finite, integer, option as validate_option, terminal


def scene(family, seed):
    """Fresh polygon perturbations, with disjoint train/validation/test seeds."""
    polygons, start, goal, spawn = original_scene(family, seed)
    rng = np.random.default_rng(seed + 91803)
    revised = []
    for polygon in polygons:
        center = polygon.mean(0)
        angle = rng.uniform(-.12, .12)
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        revised.append((polygon - center) @ rotation.T * rng.uniform(.94, 1.06)
                       + center + rng.uniform(-.12, .12, 2))
    return revised, start, goal, spawn


def install_scene():
    import src.stage3a.env
    src.stage3a.env.scene = scene


def shield_snapshot(safety, state, proposal, accepted):
    """Describe the checked bank at the next application state, without a re-solve."""
    p = getattr(safety, "pack", None)
    if p is None:
        return None
    valid = p["valid"]
    invariant = p["invariant_valid"]
    moving = p["moving"]
    eligible = invariant if invariant.any() else valid
    distance = safety.navigator.distance(state[:2])[0]
    route_gain = distance - p["route"] if np.isfinite(distance) else np.full_like(p["route"], -np.inf)
    gains = route_gain[eligible & np.isfinite(route_gain)]
    result = dict(application_state=state.tolist(), proposed_input=proposal.tolist(),
                  accepted=bool(accepted), selection=safety.detail["selection"],
                  selected_plan=safety.detail["selected_plan"], support=safety.detail["active_support_count"],
                  finite=int(valid.sum()), invariant=int(invariant.sum()),
                  finite_moving=int((valid & moving).sum()),
                  invariant_moving=int((invariant & moving).sum()),
                  forward_eligible=int((eligible & (p["controls"][0, :, 0] > 1e-3)).sum()),
                  best_eligible_route_gain_m=float(gains.max()) if len(gains) else None)
    if getattr(safety, "renewal", None) is not None:
        result["renewal"] = safety.renewal
    if getattr(safety, "escape", None) is not None:
        result["forward_escape"] = safety.escape
    if getattr(safety, "recovery_event", None) is not None:
        result["execution_recovery"] = safety.recovery_event
    return result


def checked_mobility(pack):
    """Causal evidence from the existing filter's highest-priority checked set."""
    invariant = pack["invariant_valid"]
    eligible = invariant if invariant.any() else pack["valid"]
    moving = eligible & pack["moving"]
    width = len(eligible)
    return np.array([1., eligible.sum() / width, moving.sum() / width,
                     float(moving.any())], dtype=np.float32)


class BranchRandom:
    """Change only probabilities over the plant's original legal successors."""

    def __init__(self, seed, env):
        self.rng, self.env = np.random.default_rng(seed), env

    def choice(self, choices, p=None):
        env = self.env
        if p is not None and env.branch in (2, 3):
            preferred = (np.array([18., 8.]) if (
                env.branch == 3 and (env.tick // 60) % 2)
                else np.array([5., 12.]) if env.branch == 2
                else np.array([5., 8.]))
            score = np.linalg.norm(env.graph.ends[choices] - preferred, axis=1)
            p = np.exp(-2.5 * (score - score.min()))
            p /= p.sum()
        return self.rng.choice(choices, p=p)


class RecoveryLearningEnv(RecoveryEnv):
    def __init__(self, cfg, split="train", worker=0):
        if not cfg.get("_scene_initialized"):
            install_scene()
        self.cfg = dict(cfg)
        self.service_replay = cfg.get("service_replay")
        self.cfg["training_case_seeds"] = [2 * cfg["training_layout_start"]]
        self.cfg["training_seed"] = cfg["training_seed"]
        self.history = deque(maxlen=cfg["history"])
        self.pending_requests = []
        self.active_option = np.array([0., .2, 0., -1.], dtype=np.float32)
        self.recent_action = np.zeros(4, np.float32)
        self.delay_estimate_ms = 125.
        self.last_effective_ms = 0.
        self.last_filter_ms = 0.
        self.last_chain_ms = 0.
        self.last_mobility = np.zeros(MOBILITY_FEATURES, np.float32)
        self.last_recourse = np.zeros(RECOURSE_FEATURES, np.float32)
        self.request_serial = 0
        self.latest_applied_serial = -1
        self.last_detection = False
        self.plain = False
        self.committed = np.zeros(2)
        super().__init__(self.cfg, "sac_common_filter", split, worker)
        self.case_rng = np.random.default_rng(cfg["training_seed"] + 1009 * worker)
        rows = cfg.get("historical_cases", [])
        self.historical_groups = [
            [x["case_seed"] for x in rows if x["old_outcome"] == outcome]
            for outcome in ("success", "contact", "timeout")]
        self.historical_groups = [group for group in self.historical_groups if group]
        self.delay_pairs = deque()

    def training_case(self):
        if self.delay_pairs:
            return self.delay_pairs.popleft()
        if self.historical_groups and self.case_rng.random() < self.cfg["historical_pair_probability"]:
            group = self.historical_groups[self.case_rng.integers(len(self.historical_groups))]
            case = int(self.case_rng.choice(group))
            branch = int(self.case_rng.integers(1, 4)) if case % 2 else 0
            seed = int(self.case_rng.integers(1, 2**31))
            pair = self.case_rng.choice(self.cfg["delay_levels_ms"], 2, replace=False)
            self.delay_pairs.extend(dict(case_seed=case, branch=branch, dynamic_seed=seed,
                                         delay_ms=int(d), source="historical_paired") for d in pair)
            return self.delay_pairs.popleft()
        layout = int(self.case_rng.integers(
            self.cfg["training_layout_start"],
            self.cfg["training_layout_start"] + self.cfg["training_layout_count"]))
        branch = int(self.case_rng.choice(4, p=self.cfg["training_branch_probabilities"]))
        return dict(case_seed=2 * layout + int(branch != 0), branch=branch, source="new_training")

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if "case_seed" not in options:
            options.update(self.training_case())
        self.case_source = options.get("source", "evaluation")
        self.branch = int(options.get("branch", int(options["case_seed"] % 2)))
        self.fixed_delay_ms = options.get("delay_ms")
        self.transport_ms = (float(self.fixed_delay_ms) if self.fixed_delay_ms is not None
                             else float(self.case_rng.uniform(0., self.cfg["max_delay_ms"])))
        integer("branch", self.branch, 0, self.cfg["branches"] - 1)
        if not 0 <= self.transport_ms <= self.cfg["max_delay_ms"]:
            raise ValueError(f"invalid transport delay: {self.transport_ms}")
        self.dynamic_seed = int(options.get(
            "dynamic_seed", options["case_seed"] * 17 + self.branch * 100003))
        self.target_branch_initialized = False
        self.pending_requests = []
        self.active_option = np.array([0., .2, 0., -1.], np.float32)
        self.recent_action = np.zeros(4, np.float32)
        self.request_serial = 0
        self.latest_applied_serial = -1
        self.delay_estimate_ms = 125.
        self.last_effective_ms = self.last_filter_ms = self.last_chain_ms = 0.
        self.dispatch_samples_ms = deque(maxlen=8)
        self.last_mobility.fill(0.)
        self.last_recourse.fill(0.)
        self.last_detection = False
        self.committed = np.zeros(2)
        self.queued_packet = self.active_packet = None
        self.interrupted_request = None
        self.checked_remainder = None
        self.deadline_fallbacks = 0
        self.renewal_input_changes_dispatched = 0
        self.escape_inputs_dispatched = 0
        self.active_ticks = 0
        self.committed_status = dict(backup_used=False, backup_failure=False,
                                     intervention=0., safety_compute_ms=0.)
        self.history.clear()
        obs, info = super().reset(options=options)
        self.startup_safety = None
        if self.cfg.get("retained_backup") and self.cfg.get("checked_startup_hold"):
            from .deadline_backup import CheckedRemainder

            started = perf_counter()
            self.checked_remainder, margin = CheckedRemainder.from_startup_hold(
                self.safety, self.ego, self.belief, self.map, self.committed)
            self.startup_safety = dict(tick=self.tick, margin_m=margin,
                                       checked=self.checked_remainder is not None,
                                       compute_ms=1000. * (perf_counter() - started))
        self.applied_delays = []
        self.stale_requests = 0
        self.filter_interventions = 0
        self.episode_chain, self.episode_filter, self.request_service = [], [], []
        self.observations_ms, self.tokens_ms, self.control_ms = [], [], []
        self.requests = []
        self.execution_trace = [] if self.cfg.get("trace_requests") else None
        self.control_effort = self.control_variation = 0.
        self.executor_misses = 0
        token_started = perf_counter()
        token = self.token(obs)
        for _ in range(self.cfg["history"] - 1):
            self.history.append(np.zeros_like(token))
        self.history.append(token)
        finite("initial state", self.ego, case=self.case_seed)
        history = self.hist()
        self.token_ms = 1000. * (perf_counter() - token_started)
        return history, info

    def observe(self):
        if not isinstance(self.safety, DynamicTerminalFilter):
            self.safety = DynamicTerminalFilter(
                self.cfg, self.navigator, self.goal, "dynamic_terminal_handover")
            self.safety.map = self.map
        if not self.target_branch_initialized:
            # The existence/direction branch affects only the simulator and
            # offline labels. None of these fields enter token().
            self.hidden_exists = self.branch != 0
            self.truth_rng = BranchRandom(self.dynamic_seed, self)
            self.truth_edge = int(self.truth_rng.choice(self.belief.active))
            self.target = self.target_position(0.)
            self.target_branch_initialized = True
        detected = self.belief.detected_ever
        obs = OcclusionEnv.observe(self)
        self.update["first_detection"] = self.belief.detected_ever and not detected
        waypoint = self.navigator.waypoint(self.ego[:2])
        rel, th = waypoint - self.ego[:2], self.ego[2]
        body = np.array([np.cos(th) * rel[0] + np.sin(th) * rel[1],
                         -np.sin(th) * rel[0] + np.cos(th) * rel[1]]) / 3.
        common = np.r_[
            body, min(1., self.navigator.distance(self.ego[:2])[0] / 35.),
            self.safety.last_intent, min(1., self.safety.previous_intervention),
            float(self.last_status["backup_failure"])]
        finite("legal observation", np.r_[obs, common], case=self.case_seed, tick=self.tick)
        self.base_observation = np.clip(
            np.r_[obs, common, np.zeros(6)], -1, 1).astype(np.float32)
        return self.base_observation

    def hist(self):
        return np.stack(self.history).astype(np.float32)

    def token(self, obs):
        """Allowlisted observations and known queue; no seed/truth/branch ID."""
        cfg = self.cfg
        queue = np.zeros((cfg["queue_slots"], 6), np.float32)
        now = self.tick * cfg["dt"]
        for i, packet in enumerate(self.pending_requests[:cfg["queue_slots"]]):
            # Future random completion time is deliberately absent. Only the
            # known submission age, requested policy and estimated delay enter.
            queue[i] = np.r_[packet["option"] / [3., 1., 1., 1.],
                             min(1., (now - packet["submitted_s"]) / .3), 1.]
        dt = cfg["dt"]
        previous = self.committed.copy()
        future = move_batch(self.ego, previous, dt, cfg["vmax"])
        forecast_ticks = min(3, int(np.ceil(self.delay_estimate_ms / (1000 * dt))))
        boundary_option = self.queued_packet["option"] if self.queued_packet else self.active_option
        option = boundary_option
        serial = self.queued_packet["serial"] if self.queued_packet else self.latest_applied_serial
        rate = np.array([cfg["a_rate"], cfg["k_rate"]]) * dt
        for k in range(forecast_ticks):
            predicted_boundary = now + k * dt
            for packet in self.pending_requests:
                if (packet["serial"] > serial and packet["submitted_s"]
                        + self.delay_estimate_ms / 1000. <= predicted_boundary + 1e-10):
                    option, serial = packet["option"], packet["serial"]
            desired = self.option_control(option, future)
            previous = np.clip(desired, previous - rate, previous + rate)
            future = move_batch(future, previous, dt, cfg["vmax"])
        delta = future - self.ego
        delta[2] = (delta[2] + np.pi) % (2 * np.pi) - np.pi
        th = self.ego[2]
        foresight = np.array([
            np.cos(th) * delta[0] + np.sin(th) * delta[1],
            -np.sin(th) * delta[0] + np.cos(th) * delta[1],
            np.sin(delta[2]), np.cos(delta[2]), future[3] / cfg["vmax"]])
        values = np.r_[
            obs, queue.ravel(), self.committed / [2., cfg["kmax"]],
            boundary_option / [3., 1., 1., 1.],
            self.recent_action / [3., 1., 1., 1.],
            self.delay_estimate_ms / 250., self.last_effective_ms / 400.,
            self.last_filter_ms / 100., self.tick / cfg["max_steps"],
            float(self.belief.detected_ever), foresight,
            self.last_mobility if cfg.get("mobility_foresight") else [],
            self.last_recourse if cfg.get("recourse_features") else [],
            float(self.update.get("first_detection", False))]
        assert len(values) == cfg["token_dim"], len(values)
        finite("observation token", values, case=self.case_seed, tick=self.tick)
        return np.clip(values, -1, 1).astype(np.float32)

    def option_control(self, option, state):
        """Recompute steering/speed feedback from each received actual state."""
        mode, speed, steer, _ = option
        if self.plain:
            desired_speed = (speed + 1.) * self.cfg["vmax"] / 2
            return np.array([
                np.clip(1.8 * (desired_speed - state[3]),
                        self.cfg["amin"], self.cfg["amax"]),
                steer * self.cfg["kmax"]])
        route = self.navigator.actions(
            np.asarray(state)[None], np.array([self.cfg["vmax"]]))[0]
        desired_speed = (speed + 1.) * self.cfg["vmax"] / 2
        offsets = (0., .28, -.28, 0.)
        if int(mode) == 3:
            desired_speed *= .35
        return np.array([
            np.clip(1.8 * (desired_speed - state[3]),
                    self.cfg["amin"], self.cfg["amax"]),
            np.clip(route[1] + offsets[int(mode)] + .3 * steer,
                    -self.cfg["kmax"], self.cfg["kmax"])])

    def duration(self, action):
        if self.plain:
            return 1
        span = self.cfg["max_option_ticks"] - self.cfg["min_option_ticks"]
        return int(np.clip(
            np.rint(self.cfg["min_option_ticks"] + (action[3] + 1) * span / 2),
            self.cfg["min_option_ticks"], self.cfg["max_option_ticks"]))

    def teacher_option(self, action):
        route = self.navigator.actions(
            self.ego[None], np.array([self.cfg["vmax"]]))[0]
        steer = np.clip((action[1] * self.cfg["kmax"] - route[1]) / .3, -1., 1.)
        return np.array([0., action[0], steer, -.9], np.float32)

    def solve_option(self, option, state, nominal, previous, belief):
        return self.safety.solve(state, nominal, previous, belief, self.map)

    def application_option(self, packet, state):
        return packet["option"] if packet is not None else self.active_option

    def solve_request(self, packet, option, state, nominal, previous, belief):
        return self.solve_option(option, state, nominal, previous, belief)

    def outcome(self, info):
        dispositions = {}
        applied_modes = [0] * self.cfg["modes"]
        for packet in self.requests:
            state = packet["status"]
            dispositions[state] = dispositions.get(state, 0) + 1
            if state == "applied":
                applied_modes[int(packet["option"][0])] += 1
        result = dict(case_seed=self.case_seed, branch=self.branch, dynamic_seed=self.dynamic_seed,
                    source=self.case_source,
                    transport_ms=self.transport_ms, goal=info["goal"], contact=info["collision"],
                    timeout=info["timeout"], travel_s=info["travel_time"],
                    waiting_s=info["waiting_time"], applied_ms=self.applied_delays,
                    arrived_ms=[p["arrival_ms"] for p in self.requests], executor_ms=self.episode_chain,
                    observation_ms=self.observations_ms, feature_ms=self.tokens_ms,
                    execution_compute_ms=self.control_ms,
                    shield_ms=self.episode_filter, policy_roundtrip_ms=self.request_service,
                    policy_inference_ms=[p["inference_ms"] for p in self.requests if "inference_ms" in p],
                    policy_ipc_ms=[p["ipc_ms"] for p in self.requests if "ipc_ms" in p],
                    complete_compute_ms=[p["compute_ms"] for p in self.requests],
                    application_age_from_observation_ms=self.applied_delays,
                    check_ms=[ms for p in self.requests for ms in p["checks"]],
                    admission_age_ms=[p["admission_ms"] for p in self.requests if "admission_ms" in p],
                    queue_to_application_ms=[max(0., p["application_ms"] - p["admission_ms"])
                                             for p in self.requests if p["status"] == "applied"],
                    request_dispositions=dispositions, applied_mode_counts=applied_modes,
                    executor_misses=self.executor_misses, stale_requests=self.stale_requests,
                    interventions=self.filter_interventions, minimum_gap=self.min_gap,
                    control_effort=self.control_effort, control_variation=self.control_variation)
        if self.cfg.get("retained_backup"):
            result["retained_input_on_overrun"] = self.deadline_fallbacks
        if self.execution_trace is not None:
            result["request_trace"] = [
                dict(p, option=p["option"].tolist()) for p in self.requests]
            result["execution_trace"] = self.execution_trace
        return result

    def submit(self, option, service_ms=0., inference_ms=None, ipc_ms=None, fallback_option=None):
        validate_option(option, 1 if self.plain else self.cfg["modes"])
        if fallback_option is not None:
            validate_option(fallback_option, 1 if self.plain else self.cfg["modes"])
        if not np.isfinite(service_ms) or service_ms < 0:
            raise ValueError(f"invalid policy service time: {service_ms}")
        now = self.tick * self.cfg["dt"]
        clock = self.service_replay
        input_ms = (clock["observation_ms"] + clock["feature_ms"] if clock
                    else self.observe_ms + self.token_ms)
        arrival_ms = input_ms + service_ms + self.transport_ms
        packet = dict(
            option=np.asarray(option, np.float32).copy(), submitted_s=now,
            ready_s=now + arrival_ms / 1000.,
            arrival_ms=arrival_ms, transport_ms=self.transport_ms, service_ms=float(service_ms),
            input_ms=input_ms, compute_ms=input_ms + service_ms,
            checks=[], status="pending", serial=self.request_serial)
        if inference_ms is not None:
            packet["inference_ms"] = inference_ms
        if ipc_ms is not None:
            packet["ipc_ms"] = ipc_ms
        if fallback_option is not None:
            packet["fallback_option"] = np.asarray(fallback_option, np.float32).copy()
        self.pending_requests.append(packet)
        self.requests.append(packet)
        self.request_service.append(float(service_ms))
        self.request_serial += 1
        self.recent_action = np.asarray(option, np.float32).copy()

    def advance(self):
        began = perf_counter()
        clock = self.service_replay
        now = self.tick * self.cfg["dt"]
        if self.queued_packet and self.queued_packet is not self.active_packet:
            self.active_packet = self.queued_packet
            self.active_option = self.active_packet["option"]
            self.latest_applied_serial = self.active_packet["serial"]
            self.active_ticks = 0
            self.last_effective_ms = 1000 * (now - self.active_packet["submitted_s"])
            arrival = self.active_packet["arrival_ms"]
            self.delay_estimate_ms = .8 * self.delay_estimate_ms + .2 * min(
                arrival, self.cfg["max_delay_ms"])
            self.applied_delays.append(self.last_effective_ms)
            self.active_packet.update(status="applied", application_ms=self.last_effective_ms)
        waiting = []
        for packet in self.pending_requests:
            if packet["serial"] == self.latest_applied_serial:
                continue
            if packet["serial"] < self.latest_applied_serial:
                packet["status"] = "superseded"
            elif self.update.get("first_detection") and packet["submitted_s"] < now:
                packet["status"] = "invalidated_on_reveal"
            else:
                waiting.append(packet)
                continue
            self.stale_requests += 1
        self.pending_requests = waiting
        observation_ms = clock["observation_ms"] if clock else self.observe_ms
        feature_ms = clock["feature_ms"] if clock else self.token_ms
        input_ms = observation_ms + feature_ms
        context = dict(case=self.case_seed, tick=self.tick)
        finite("pre-step state", self.ego, **context)
        control = self.committed.copy()
        finite("committed control", control, **context)
        next_state = move_batch(self.ego, control, self.cfg["dt"], self.cfg["vmax"])
        finite("application state forecast", next_state, **context)
        next_belief = propagated(self.belief, self.tick + 1)
        retained = self.cfg.get("retained_backup")
        budget_ms = self.cfg["executor_budget_ms"]
        fallback = None
        prior_remainder = self.checked_remainder if retained else None
        fallback_ready_ms = None
        if prior_remainder is not None:
            fallback = prior_remainder.at_next_tick(
                self.tick, self.ego, control, next_state, self.belief, self.cfg)
            elapsed_ms = clock["prepare_ms"] if clock else 1000 * (perf_counter() - began)
            fallback_ready_ms = input_ms + elapsed_ms
            if fallback_ready_ms > budget_ms:
                fallback = None
        position_before = self.ego[:2].copy()
        before = float(self.navigator.distance(position_before)[0])
        wall_preparation_ms = 1000 * (perf_counter() - began)
        preparation_ms = clock["prepare_ms"] if clock else wall_preparation_ms
        coordinated = self.cfg.get("admission_coordination")
        original_reserve = max(self.last_filter_ms, 20.)
        dispatch_reserve = original_reserve
        if coordinated and self.dispatch_samples_ms:
            # Measure whole dispatch work, excluding request transport and waiting.
            # A single prior scheduling spike does not reserve the next boundary.
            recent = sorted(self.dispatch_samples_ms)
            dispatch_reserve = max(20., recent[(len(recent) - 1) * 3 // 4])
        slack = budget_ms - dispatch_reserve
        ready = [p for p in waiting if max(input_ms + preparation_ms,
                                          (p["ready_s"] - now) * 1000.) <= slack]
        candidate = max(ready, key=lambda p: p["serial"], default=self.active_packet)
        new_request = candidate is not None and candidate is not self.active_packet
        pending_packet = max(waiting, key=lambda p: p["serial"], default=None)
        option = self.application_option(candidate, next_state)
        nominal = self.option_control(option, next_state)
        finite("nominal control", nominal, **context)
        safety = self.safety
        speed = np.clip(next_state[3] + nominal[0] / 1.8, 0, self.cfg["vmax"])
        safety.request = np.array([speed, nominal[1]])
        if self.cfg.get("execution_recovery"):
            wait_ms = (candidate["ready_s"] - now) * 1000. if new_request else 0.
            available_ms = budget_ms + preparation_ms - max(input_ms + preparation_ms, wait_ms)
            safety.recovery_deadline = began + (
                available_ms - preparation_ms + wall_preparation_ms) / 1000.
            safety.recovery_stalled_ticks = self.stalled_ticks
            safety.recovery_lead_state = self.ego
        if self.cfg.get("acceptance_aware"):
            source = pending_packet if pending_packet is not None else candidate
            wait_ms = (source["ready_s"] - now) * 1000. if source is not None else 0.
            slack_ms = budget_ms - max(self.last_filter_ms, 20.)
            expected_extra_ms = max(self.last_filter_ms, 20.) + self.cfg.get(
                "acceptance_planning_overhead_ms", 18.)
            wait_ticks = max(0, int(np.ceil(max(0., wait_ms + expected_extra_ms - budget_ms) /
                                             (1000. * self.cfg["dt"]))))
            safety.acceptance_context = dict(
                pending=source is not None, pending_serial=(source["serial"] if source else None),
                pending_wait_ms=float(max(0., wait_ms)), expected_wait_ticks=wait_ticks,
                candidate_ready=bool(new_request), candidate_serial=(
                    candidate["serial"] if new_request else None),
                slack_ms=float(slack_ms), budget_ms=float(budget_ms),
                expected_extra_ms=float(expected_extra_ms), current_tick=int(self.tick),
                proactive=bool(self.last_mobility[2] < self.cfg.get(
                    "acceptance_proactive_mobility", .15)))
        if self.cfg.get("contingent_recovery"):
            pending_wait_ms = max(0., 1000. * (pending_packet["ready_s"] - now)) if pending_packet else 0.
            pending_boundary_margin_ms = slack - max(input_ms + preparation_ms, pending_wait_ms)
            wait_ticks = (int(np.ceil(max(0., pending_wait_ms - slack) /
                                      (1000. * self.cfg["dt"]))) if pending_packet else 0)
            safety.acceptance_context = dict(
                expected_wait_ticks=wait_ticks, margin_ms=float(pending_boundary_margin_ms),
                pending_serial=pending_packet["serial"] if pending_packet else None,
                detected=bool(self.belief.detected_ever))
        next_control, next_status = self.solve_request(candidate, option, next_state, nominal, control, next_belief)
        self.last_filter_ms = (clock["filter_ms"] if clock
                               else float(next_status["safety_compute_ms"]))
        finite("shield control and timing", np.r_[next_control, self.last_filter_ms], **context)
        if retained:
            from .deadline_backup import CheckedRemainder

            remainder = CheckedRemainder.from_solution(
                safety, next_belief, next_control, allow_local_prefix=self.cfg.get("deadline_prefix_backup", False))
        mobility = checked_mobility(safety.pack) if self.cfg.get("mobility_foresight") else None
        recourse = (summarize_recourse(safety.pack, next_state, safety)
                    if self.cfg.get("recourse_features") else None)
        ready_wait = (candidate["ready_s"] - now) * 1000. if new_request else 0.
        wall_scheduling_ms = 1000 * (perf_counter() - began)
        scheduling_ms = (preparation_ms + clock["dispatch_ms"]
                         + clock.get("dispatch_add_ms", {}).get(str(self.tick + 1), 0.)
                         if clock else wall_scheduling_ms)
        if coordinated:
            self.dispatch_samples_ms.append(scheduling_ms - preparation_ms)
        self.last_chain_ms = max(input_ms + preparation_ms, ready_wait) + (
            scheduling_ms - preparation_ms)
        accepted = self.last_chain_ms <= budget_ms
        self.executor_misses += int(not accepted)
        self.episode_chain.append(self.last_chain_ms)
        self.episode_filter.append(self.last_filter_ms)
        self.observations_ms.append(observation_ms)
        self.tokens_ms.append(feature_ms)
        self.control_ms.append(input_ms + scheduling_ms)
        executed_status = self.committed_status
        if new_request:
            candidate["checks"].append(scheduling_ms)
            candidate["compute_ms"] += scheduling_ms
            if candidate["submitted_s"] < now:
                candidate["compute_ms"] += input_ms
            if accepted:
                candidate.update(status="admitted", admission_ms=(
                    (now - candidate["submitted_s"]) * 1000. + self.last_chain_ms))
            else:
                candidate["status"] = "check_overrun"
        if accepted:
            self.committed = next_control.copy()
            self.committed_status = next_status
            self.queued_packet = candidate
            renewal = getattr(safety, "renewal", None)
            if renewal is not None:
                self.renewal_input_changes_dispatched += int(renewal["input_changed"])
            escape = getattr(safety, "escape", None)
            if escape is not None:
                self.escape_inputs_dispatched += int(escape["input_changed"])
            if retained:
                self.checked_remainder = remainder
        else:
            self.committed_status = dict(executed_status, backup_failure=True)
            if retained:
                # The late solve mutated the filter, but its plan was never dispatched.
                safety.certificate = safety.committed = None
                safety.last_intent = np.zeros_like(safety.last_intent)
                safety.previous_intervention = 0.
                if fallback is not None:
                    self.committed = fallback
                    self.committed_status.update(backup_used=True, backup_failure=prior_remainder.prefix_samples is not None)
                    self.deadline_fallbacks += 1
                else:
                    self.checked_remainder = None
        dispatch_evidence = None
        if self.execution_trace is not None and self.cfg.get("trace_safety_evidence"):
            from .dispatch_evidence import snapshot

            # Capture the selected output before integration and observation.
            # The budget above already governs admission of the command.
            dispatch_evidence = snapshot(safety, next_belief, accepted, prior_remainder, fallback,
                                         fallback_ready_ms, self.committed, self.cfg.get("trace_safety_plan"))
        if mobility is not None:
            if not retained or accepted:
                self.last_mobility = mobility
            else:
                self.last_mobility.fill(0.)
        if recourse is not None:
            self.last_recourse[:] = recourse if accepted else 0.
        # Reuse the original integration and collision tests with the
        # physically committed input. The fresh solution is for the NEXT tick.
        safety.solve = lambda *_: (control, executed_status)
        from src.stage2.experiment import normalized
        old_u = self.prev_u.copy()
        try:
            obs, _, terminated, truncated, info = OcclusionEnv.step(
                self, normalized(nominal, self.cfg))
        finally:
            del safety.solve
        self.active_ticks += 1
        finite("integrated state", self.ego, **context)
        after = float(self.navigator.distance(self.ego[:2])[0])
        if any(np.isnan(value) or value == -np.inf for value in (before, after)):
            raise FloatingPointError(f"invalid route potential: {context}, {before} -> {after}")
        if np.isfinite(before) and np.isfinite(after):
            progress = before - after
        else:
            # A disconnected graph must not poison replay. Use the same
            # local scale on both sides of the physical transition.
            progress = (np.linalg.norm(self.goal - position_before)
                        - np.linalg.norm(self.goal - self.ego[:2]))
        self.filter_interventions += int(info["intervention"] > .05)
        reward = self.cfg["reward_progress"] * progress - self.cfg["reward_time"]
        reward -= .01 * info["intervention"]
        reward -= .004 * float(np.linalg.norm((self.prev_u - old_u) / [3.5, 1.3]))
        used_input = np.asarray(info["executed_action"])
        if self.execution_trace is not None:
            self.execution_trace.append(dict(
                tick=self.tick, state=self.ego.tolist(), executed=used_input.tolist(),
                nominal_for_next_tick=nominal.tolist(),
                active_request=self.latest_applied_serial,
                considered_request=(candidate["serial"] if new_request else None),
                admitted=bool(accepted and new_request),
                executor_miss=not accepted, revealed=bool(self.update["first_detection"]),
                detected=bool(self.belief.detected_ever),
                route_m=after if np.isfinite(after) else None,
                goal_distance_m=float(np.linalg.norm(self.goal - self.ego[:2])),
                minimum_gap_m=float(self.min_gap) if np.isfinite(self.min_gap) else None,
                shield_intervention=float(info["intervention"])))
            if dispatch_evidence is not None:
                self.execution_trace[-1]["dispatch_evidence"] = dispatch_evidence
            if self.cfg.get("trace_shield"):
                self.execution_trace[-1]["checked_at_next_boundary"] = shield_snapshot(
                    safety, next_state, next_control, accepted)
            if self.cfg.get("trace_admission"):
                self.execution_trace[-1]["admission_clock"] = dict(
                    eligibility_ms=slack, source_input_ms=input_ms, prepare_ms=preparation_ms,
                    dispatch_ms=scheduling_ms - preparation_ms, chain_ms=self.last_chain_ms,
                    wall_dispatch_ms=wall_scheduling_ms - wall_preparation_ms,
                    waiting_offsets_ms=[[p["serial"], 1000. * (p["ready_s"] - now)] for p in waiting
                                        if p is not self.active_packet],
                    ready_serials=[p["serial"] for p in ready if p is not self.active_packet],
                    request_ready_ms=ready_wait if new_request else None)
                if coordinated or self.cfg.get("contingent_recovery"):
                    self.execution_trace[-1]["admission_clock"].update(
                        dispatch_reserve_ms=dispatch_reserve, original_reserve_ms=original_reserve,
                        actual_margin_ms=budget_ms - self.last_chain_ms)
            if retained:
                source = "fresh_check" if accepted else "unchecked_hold"
                if not accepted and fallback is not None:
                    source = "retained_check" if prior_remainder.prefix_samples is None else "retained_local_prefix"
                self.execution_trace[-1]["next_input_source"] = source
        self.control_effort += float(np.square(used_input / [3.5, 1.3]).sum()) * self.cfg["dt"]
        self.control_variation += float(np.linalg.norm((used_input - old_u) / [3.5, 1.3]))
        if info["goal"]:
            reward += self.cfg["reward_success"]
        if info["collision"]:
            reward += self.cfg["reward_contact"]
        if info["timeout"]:
            reward += self.cfg["reward_timeout"]
        finite("step reward", reward, **context)
        terminal(terminated or truncated, info["goal"], info["collision"], info["timeout"])
        token_started = perf_counter()
        self.history.append(self.token(obs))
        history = self.hist()
        self.token_ms = 1000. * (perf_counter() - token_started)
        return history, float(reward), terminated or truncated, info

    def effective_option(self, action):
        return action

    def rollout(self, action, service_ms=0., inference_ms=None, ipc_ms=None,
                capture_physics=False, interrupt=None, resume=False, fallback_option=None):
        if resume:
            action, serial, prior_steps = self.interrupted_request
        else:
            action = self.effective_option(action)
            self.submit(action, service_ms, inference_ms, ipc_ms, fallback_option)
            serial, prior_steps = self.request_serial - 1, 0
        self.interrupted_request = None
        total, elapsed, done, info = 0., 0, False, None
        mobility_cost = 0.
        physics = []
        gamma_m = self.cfg.get("mobility_discount")
        duration = self.duration(action)
        while True:
            previous_misses = self.executor_misses
            hist, reward, done, info = self.advance()
            if capture_physics:
                physics.append((np.asarray(info["executed_action"]).copy(),
                                self.latest_applied_serial == serial,
                                self.executor_misses != previous_misses))
            total += self.cfg["gamma"] ** elapsed * reward
            if gamma_m is not None and not info["goal"]:
                mobility_cost += (1. - gamma_m) * gamma_m ** elapsed * (1. - self.last_mobility[-1])
            elapsed += 1
            option_complete = self.latest_applied_serial == serial and self.active_ticks >= duration
            if (done or self.plain or self.update.get("first_detection") or prior_steps + elapsed >= duration + 8
                    or option_complete):
                break
            if interrupt is not None:
                decision_started = perf_counter()
                interrupted = interrupt()
                self.token_ms += 1000. * (perf_counter() - decision_started)
                if interrupted:
                    self.interrupted_request = (action, serial, prior_steps + elapsed)
                    break
        info.update(
            duration=elapsed, branch=self.branch,
            transport_ms=self.transport_ms,
            arrival_delay_estimate_ms=self.delay_estimate_ms,
            physical_application_ms=self.last_effective_ms,
            request_applied=self.latest_applied_serial == serial, effective_option=action,
            mobility_cost=float(mobility_cost))
        if capture_physics:
            info["option_execution"] = physics
        return hist, total, done, info
