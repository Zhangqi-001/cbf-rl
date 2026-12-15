"""Topology-Reachability Asynchronous Continuous Residual RL (TR-ACR-RL) runtime & safety projection."""

from collections import deque
from time import perf_counter
import numpy as np

from src.stage2b.motion import move_batch

from .anticipatory_skills import (
    accept_anticipatory_tail,
    extract_obs_and_mask,
    opposite_channel_geometry,
    shoot_opposite_channel_route,
)
from .async_residual_policy import CONT_ACT_DIM, HIST_LEN, STEP_DIM, TOPO_DIM
from .corridor_pace import FALLBACK, Tail
from .eacr import EACREnv, clock_view
from .execution_recovery import ExecutionRecoveryFilter
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from .safe_progress_exit import assess
from .visibility_fallback import checked_prefix_lengths


class AsyncResidualEnv(EACREnv):
    """Attach causal async queue telemetry and v13's real-time nominal command to the safety filter."""

    def solve_request(self, packet, option, state, nominal, previous, belief):
        clk = clock_view(self)
        self.safety._causal_queue_info = (len(clk.pending), float(clk.arrival_ms))
        self.safety._v13_nominal = np.asarray(nominal, dtype=np.float32).copy()
        return super().solve_request(packet, option, state, nominal, previous, belief)


def build_step_and_topo_features(shield, pack, original, tier, queue_info, alt_plan, on_opp, prev_sup_n_mean, delay_jitter_ms=0.0):
    """Extract strictly legal, mirror-invariant 30-dim step state + 18-dim 3-hop topology-reachability vector."""
    state, previous = shield.application
    cfg = shield.cfg
    belief = shield.legal_support
    tick = int(belief.tick)
    period = int(cfg["target_period_steps"])
    vmax, kmax = float(cfg["vmax"]), float(cfg["kmax"])

    # Reuse our verified 40-dim legal extractor (last 18 dims = mirror-invariant 3-hop topology & reachability!)
    obs40, _ = extract_obs_and_mask(shield, tier, queue_info, alt_plan)
    topo = obs40[22:40].astype(np.float32)

    portal = shield.island or shield.portal
    if portal is not None:
        forward, normal = portal.direction, portal.normal
        lane0 = float(portal.lanes[0])
    else:
        vec = shield.goal - state[:2]
        norm = max(1e-6, float(np.linalg.norm(vec)))
        forward = vec / norm
        normal = np.array([-forward[1], forward[0]])
        lane0 = float(state[:2] @ normal)

    s = float(state[:2] @ forward)
    n = float(state[:2] @ normal)
    sg = float(shield.goal @ forward)
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    dh = side * float(((state[2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi)
    k_prev_signed = side * float(previous[1])
    v = float(state[3])

    v13_nom = getattr(shield, "_v13_nominal", None)
    if v13_nom is None:
        v13_nom = pack["controls"][0, original]
    inc_u = pack["controls"][0, original]

    active = belief.active
    graph = belief.graph
    detected_ever = 1.0 if belief.detected_ever else 0.0
    last_det = 1.0 if belief.last_update.get("detection", False) else 0.0
    retreat_obs = 1.0 if getattr(shield, "progress_observed_retreat", False) else 0.0
    approach_obs = 0.0
    if last_det > 0.5 and len(active):
        motion = (graph.ends[active] - graph.starts[active]) @ normal
        if np.all(motion < -1e-8):
            approach_obs = 1.0
    occupied = 1.0 if getattr(shield, "occupied_channel", False) else 0.0

    phase = (tick % period) / float(period)
    ticks_to_obs = (period - (tick % period)) / float(period)
    if len(active):
        pts = graph.positions(active, phase)
        sup_s = pts @ forward
        sup_n = pts @ normal
        min_sup_s = float(sup_s.min())
        min_sup_n_dist = float(np.abs(sup_n - n).min())
        mean_sup_n = float(sup_n.mean())
    else:
        min_sup_s = sg
        min_sup_n_dist = 6.0
        mean_sup_n = n

    sup_vel_n = 0.0 if prev_sup_n_mean is None else float(np.clip((mean_sup_n - prev_sup_n_mean) / 1.5, -2.0, 2.0))

    pending_cnt = 0.0 if queue_info is None else float(queue_info[0])
    delay_ms = (100.0 if queue_info is None else float(queue_info[1])) + float(delay_jitter_ms)
    delay_ms = float(np.clip(delay_ms, 0.0, 250.0))

    tier_code = (
        1.0 if tier == "invariant" else
        (0.5 if tier == "finite_only" else
         (-0.5 if tier == "uncertified_information_maneuver" else -1.0))
    )
    base_m = shield.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2)
    inc_span = float(checked_prefix_lengths(base_m)[0]) / float(max(1, shield.steps))

    step_vec = np.array([
        np.clip((sg - s) / 20.0, -1.0, 2.0),
        np.clip((n - lane0) / 3.0, -2.5, 2.5),
        np.sin(dh),
        np.cos(dh),
        v / vmax,
        np.clip(float(previous[0]) / 2.0, -1.5, 1.5),
        np.clip(k_prev_signed / kmax, -1.5, 1.5),
        np.clip(float(v13_nom[0]) / 2.0, -1.5, 1.5),
        np.clip(side * float(v13_nom[1]) / kmax, -1.5, 1.5),
        np.clip(float(inc_u[0]) / 2.0, -1.5, 1.5),
        np.clip(side * float(inc_u[1]) / kmax, -1.5, 1.5),
        min(tick / 350.0, 1.5),
        np.sin(2.0 * np.pi * phase),
        np.cos(2.0 * np.pi * phase),
        ticks_to_obs,
        detected_ever,
        last_det,
        retreat_obs,
        approach_obs,
        occupied,
        np.log1p(len(active)) / 6.0,
        np.clip((min_sup_s - s) / 10.0, -1.5, 2.0),
        np.clip(min_sup_n_dist / 6.0, 0.0, 2.0),
        np.clip((mean_sup_n - n) / 6.0, -2.0, 2.0),
        sup_vel_n,
        np.clip(pending_cnt / 5.0, 0.0, 2.0),
        np.clip(delay_ms / 150.0, 0.0, 2.0),
        tier_code,
        inc_span,
        1.0 if on_opp else 0.0,
    ], dtype=np.float32)
    assert len(step_vec) == STEP_DIM and len(topo) == TOPO_DIM
    return step_vec, topo, mean_sup_n


def execute_opposite_channel_safe(shield, pack, original, tier, state, previous, tick, plan, speed_scale=1.0):
    """Track opposite-channel shooting curve under strict safety across invariant/finite/FALLBACK/uncertified_info."""
    if plan is None or shield.island is None:
        return original, tier
    if tier not in ("invariant", "finite_only", FALLBACK, "uncertified_information_maneuver"):
        return original, tier
    along = float(state[:2] @ shield.island.direction)
    if along >= plan["s_exit"] - 0.8:
        return original, tier
    cfg = shield.cfg
    poses, ctrls, arc, tree = plan["poses"], plan["ctrls"], plan["arc"], plan["tree"]
    _, idx = tree.query(state[:2])
    s_now = arc[idx]
    cuts = np.unique([1, 5, 11, shield.brake_tick])
    # Never overspeed the curvature-limited S-turn before entering the straight opposite channel!
    in_turn = idx < int(plan.get("turn_ticks", 40))
    s_hi = float(np.clip(speed_scale, 0.65, 1.00 if in_turn else 1.15))
    s_lo = max(0.50, 0.65 * s_hi)
    scales = np.unique([s_lo, min(1.0, s_hi), s_hi])
    cut_g, sc_g = (g.ravel() for g in np.meshgrid(cuts, scales, indexing="ij"))
    n = len(cut_g) + 1
    paths = np.empty((shield.steps + 1, n, 4))
    controls = np.empty((shield.steps, n, 2))
    paths[0] = state
    last = np.broadcast_to(previous, (n, 2))
    for step in range(shield.steps):
        q = paths[step]
        _, qi = tree.query(q[:, :2])
        h = poses[qi, 2]
        side_v = np.stack((-np.sin(h), np.cos(h)), axis=1)
        ct = np.sum((q[:, :2] - poses[qi, :2]) * side_v, axis=1)
        dh = (q[:, 2] - h + np.pi) % (2.0 * np.pi) - np.pi
        ci = np.minimum(len(ctrls) - 1, qi)
        k_fb = ctrls[ci, 1] - 2.6 * np.sin(dh) - 2.2 * ct
        v_ref = np.maximum(0.35, poses[np.minimum(len(poses) - 1, qi + 2), 3])
        braking = step >= cut_g
        a_drive = 2.0 * (sc_g * v_ref[:-1] - q[:-1, 3])
        ol_i = min(len(ctrls) - 1, idx + step)
        a_ol = ctrls[ol_i, 0] if step < shield.brake_tick else cfg["amin"]
        a_cmd = np.r_[np.where(braking, cfg["amin"], a_drive), a_ol]
        k_cmd = k_fb.copy()
        if step < shield.brake_tick and abs(ct[-1]) < 0.05:
            k_cmd[-1] = ctrls[ol_i, 1]
        last = np.clip(np.c_[a_cmd, k_cmd], *shield.bounds(last))
        controls[step] = last
        paths[step + 1] = move_batch(q, last, cfg["dt"], cfg["vmax"])

    if tier in ("invariant", "finite_only", FALLBACK):
        full, margin, adjusted, spans, floor, terminal, valid = assess(shield, pack, original, tier, paths, controls, tick)
        ids = np.flatnonzero(valid)
        if not len(ids):
            return original, tier
        e_mid, i_mid = tree.query(paths[min(10, shield.steps), ids, :2])
        e_end, i_end = tree.query(paths[-1, ids, :2])
        prog = 0.70 * (arc[i_mid] - s_now) + 0.30 * (arc[i_end] - s_now) - 4.0 * e_mid - 2.0 * e_end
        j = int(ids[np.lexsort((-margin[ids], -spans[ids], -prog))[0]])
        tail = Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
        return accept_anticipatory_tail(shield, pack, original, tier, state, tail, floor, maneuver="opp_channel_cont")

    # Strict-safety continuation under uncertified_information_maneuver (static_valid & immediate>=0 & span>=floor)
    full, static, margin, adjusted = ExecutionRecoveryFilter.inspect(shield, paths, controls, tick)
    spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
    floor = int(checked_prefix_lengths(shield.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2))[0])
    valid = static & (adjusted[:9].min(axis=(0, 2)) >= 0.0) & (spans >= floor)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return original, tier
    e_mid, i_mid = tree.query(paths[min(10, shield.steps), ids, :2])
    e_end, i_end = tree.query(paths[-1, ids, :2])
    prog = 0.70 * (arc[i_mid] - s_now) + 0.30 * (arc[i_end] - s_now) - 4.0 * e_mid - 2.0 * e_end
    j = int(ids[np.lexsort((-margin[ids], -spans[ids], -prog))[0]])
    term_m = float(shield.terminal_margin(paths[-1:, j, :2])[0][0])
    idx_new = ExecutionRecoveryFilter.append_choice(
        shield, pack, paths[:, j], controls[:, j], adjusted[:, j], term_m, False, previous, finite=bool(full[j])
    )
    if "search_route" in pack and len(pack["search_route"]) < pack["controls"].shape[1]:
        pack["search_route"] = np.r_[pack["search_route"], 0.0]
    new_tier = "finite_only" if bool(full[j]) else tier
    current = pack["controls"][0, original]
    shield.continuity_dispatch = None
    shield.recovery_event = dict(
        kind="async_residual_rl", selected=True, maneuver="opp_channel_info",
        original_input=current.copy(), new_input=controls[0, j].copy(),
        incumbent_tier=tier, selected_tier=new_tier,
        margin_m=float(adjusted[:, j].min()), span=int(spans[j]), incumbent_span=int(floor),
        input_changed=not np.allclose(controls[0, j], current, atol=1e-8, rtol=0.0),
        application_state=state.copy(),
    )
    return idx_new, new_tier


def execute_continuous_primary_residual(shield, pack, original, tier, state, previous, tick, cont_act):
    """Safety-verified 8-tail projection of continuous RL action [u_v, u_n, u_cut, u_gate] in primary corridor."""
    if tier not in ("invariant", "finite_only", FALLBACK):
        return original, tier
    if (shield.recovery_event or {}).get("kind") in (
        "corridor_window", "safe_progress_continuity", "safe_progress", "corridor_pace", "renewed"
    ):
        return original, tier
    portal = shield.island or shield.portal
    if portal is None:
        return original, tier

    u_v, u_n, u_cut, u_gate = (float(cont_act[i]) for i in range(4))
    gate_alpha = 1.0 / (1.0 + np.exp(-2.5 * u_gate))
    if gate_alpha < 0.55:
        return original, tier

    forward, normal = portal.direction, portal.normal
    along = float(state[:2] @ forward)
    if along >= float(portal.exit) + 3.5:
        return original, tier

    cfg = shield.cfg
    vmax = float(cfg["vmax"])
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    lane0 = float(portal.lanes[0])
    lane_hi = float(portal.lanes[-1])
    goal_n = float(shield.goal @ normal)

    # Direct physics-aligned continuous speed [0.55, vmax], lateral lane [lane0, lane_hi], and full legal brake_tick horizon!
    v_min = 0.55
    v_des = float(np.clip(v_min + 0.5 * (u_v + 1.0) * (vmax - v_min), 0.50, vmax))
    n_des = float(np.clip(lane0 + 0.5 * (u_n + 1.0) * (lane_hi - lane0), lane0, lane_hi))
    max_cut = max(1, int(shield.brake_tick))
    cut_des = int(np.clip(round(1 + 0.5 * (u_cut + 1.0) * (max_cut - 1)), 1, max_cut))

    # Compact 8-tail safety-verified bank with smooth cubic exit-lane blending (<1.5ms!)
    cuts = np.unique([1, max(4, cut_des // 2), cut_des, max_cut])
    speeds = np.unique([max(0.45, v_des - 0.25), v_des])
    cg, vg = (g.ravel() for g in np.meshgrid(cuts, speeds, indexing="ij"))
    n = len(cg)
    paths = np.empty((shield.steps + 1, n, 4))
    controls = np.empty((shield.steps, n, 2))
    paths[0] = state
    last = np.broadcast_to(previous, (n, 2))
    s_b0 = float(portal.exit) - 0.5
    s_b1 = float(portal.exit) + 3.0
    b_span = max(0.5, s_b1 - s_b0)
    for step in range(shield.steps):
        q = paths[step]
        qs = q[:, :2] @ forward
        qn = q[:, :2] @ normal
        u_b = np.clip((qs - s_b0) / b_span, 0.0, 1.0)
        n_ref = n_des + (goal_n - n_des) * (u_b * u_b * (3.0 - 2.0 * u_b))
        off = n_ref - qn
        dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
        k_req = 1.8 * side * off - 2.3 * np.sin(dh)
        a_req = np.where(step < cg, 2.5 * (vg - q[:, 3]), cfg["amin"])
        last = np.clip(np.c_[a_req, k_req], *shield.bounds(last))
        controls[step] = last
        paths[step + 1] = move_batch(q, last, cfg["dt"], vmax)

    full, margin, adjusted, spans, floor, terminal, valid = assess(shield, pack, original, tier, paths, controls, tick)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return original, tier

    # Score valid tails by adherence to continuous RL target (v_des, n_des, cut_des) while preferring full witness!
    v_mid = paths[min(5, shield.steps), ids, 3]
    n_mid = paths[min(5, shield.steps), ids, :2] @ normal
    v_err = np.abs(v_mid - v_des)
    n_err = np.abs(n_mid - n_des)
    c_err = np.abs(cg[ids] - cut_des) / float(max(1, max_cut))
    score = 2.5 * full[ids].astype(float) - 1.8 * v_err - 1.6 * n_err - 0.7 * c_err
    j = int(ids[np.lexsort((-margin[ids], -spans[ids], -score))[0]])
    current = pack["controls"][0, original]
    if np.allclose(controls[0, j], current, atol=1e-8, rtol=0.0):
        return original, tier
    tail = Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
    chosen, label = accept_anticipatory_tail(
        shield, pack, original, tier, state, tail, floor,
        maneuver="async_cont_residual", v_des=v_des, n_des=n_des, cut_des=cut_des, gate_alpha=gate_alpha,
    )
    shield.recovery_event["kind"] = "async_residual_rl"
    return chosen, label


class AsyncResidualFilterMixin:
    """Closed-loop continuous residual/takeover RL interface above unmodified Continuity."""

    policy_mode = "native"  # "native" | "rl" | "scripted_profile"
    rl_model = None
    rl_deterministic = True
    decision_stride = 4
    scripted_spec = None  # dict for Stage-A continuous curriculum exploration bank
    delay_jitter_ms = 0.0

    def __init__(self, *args):
        super().__init__(*args)
        self._causal_queue_info = (0, 100.0)
        self._v13_nominal = None
        self.alt_plan = None
        self.alt_checked = False
        self.alt_done = False
        self.channel_choice = 0
        self.channel_decided = False
        self.last_rl_tick = -100
        self.prev_detected = False
        self.prev_retreat = False
        self.prev_sup_n_mean = None
        self.hist_buf = deque(maxlen=HIST_LEN)
        self.current_cont_act = np.array([0.0, -1.0, 0.0, -1.0], dtype=np.float32)
        self.rl_trace = []
        self.rl_infer_ms = []
        self.cont_applied_ticks = 0
        self.crossed_milestone = False

    def _get_seq(self, step_vec):
        if not len(self.hist_buf):
            for _ in range(HIST_LEN):
                self.hist_buf.append(step_vec.copy())
        else:
            self.hist_buf.append(step_vec.copy())
        return np.stack(list(self.hist_buf), axis=0).astype(np.float32)

    def _scripted_action(self, tick, state, portal, spec):
        """Structured continuous curriculum profiles for Stage-A train-split exploration only."""
        kind = spec["kind"]
        vmax = float(self.cfg["vmax"])
        v_min = 0.55
        if kind == "native":
            return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0
        if kind == "opp_channel":
            # Never emit opp_channel active-gate labels when no valid opposite-channel shooting curve exists!
            if self.alt_plan is None:
                return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0
            return np.array([spec.get("opp_uv", 0.0), -1.0, 0.5, 0.90], dtype=np.float32), 1
        detected = bool(self.legal_support.detected_ever)
        along = float(state[:2] @ portal.direction) if portal is not None else 0.0
        if kind == "pace_profile":
            if (not detected) and (portal is None or along < float(portal.entry) + 1.5):
                v_tgt = float(spec["v_pre"])
                uv = float(np.clip(2.0 * (v_tgt - v_min) / max(0.1, vmax - v_min) - 1.0, -0.95, 0.95))
                return np.array([uv, -1.0, float(spec.get("cut_pre", 0.5)), 0.90], dtype=np.float32), 0
            return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0
        if kind == "c40_cont":
            if not detected and portal is not None:
                v = float(state[3])
                proj_stop = along + (v * v) / 2.40 + 0.35 * v
                if along < float(portal.entry) and proj_stop > float(portal.exit) - 2.70:
                    uv = float(np.clip(2.0 * (0.75 - v_min) / max(0.1, vmax - v_min) - 1.0, -0.95, 0.95))
                    return np.array([uv, -1.0, -0.2, 0.90], dtype=np.float32), 0
            return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0
        return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if self.policy_mode == "native":
            return original, tier
        if tier not in ("invariant", "finite_only", FALLBACK, "uncertified_information_maneuver"):
            return original, tier

        state, previous = self.application
        tick = int(self.legal_support.tick)
        portal = self.island or self.portal

        # Compute map-only opposite-channel shooting route once at t=0 if island exists
        if not self.alt_checked:
            self.alt_checked = True
            if self.island is not None:
                self.alt_plan = shoot_opposite_channel_route(self, state, previous)

        # Check if episode has already exited conflict zone -> hand back cleanly to v13 cruise!
        if portal is None:
            return original, tier
        along = float(state[:2] @ portal.direction)
        if self.channel_choice == 1 and self.alt_plan is not None and along >= self.alt_plan["s_exit"] - 0.8:
            self.alt_done = True
            return original, tier
        if self.channel_choice == 0 and along >= float(portal.exit) + 3.5:
            return original, tier

        # Event-triggered + periodic asynchronous continuous RL cadence
        det_now = bool(self.legal_support.detected_ever)
        ret_now = bool(getattr(self, "progress_observed_retreat", False))
        event_trig = (not self.channel_decided) or (det_now and not self.prev_detected) or (ret_now and not self.prev_retreat)
        self.prev_detected, self.prev_retreat = det_now, ret_now

        if event_trig or (tick - self.last_rl_tick >= self.decision_stride):
            t0 = perf_counter()
            step_vec, topo, sup_n_mean = build_step_and_topo_features(
                self, pack, original, tier, self._causal_queue_info, self.alt_plan,
                self.channel_choice == 1, self.prev_sup_n_mean, delay_jitter_ms=self.delay_jitter_ms,
            )
            self.prev_sup_n_mean = sup_n_mean
            seq = self._get_seq(step_vec)
            allow_opp = (not self.channel_decided) and (self.alt_plan is not None)

            if self.policy_mode == "scripted_profile" and self.scripted_spec is not None:
                cont_act, chan = self._scripted_action(tick, state, portal, self.scripted_spec)
                if not allow_opp:
                    chan = self.channel_choice
                raw_z = np.arctanh(np.clip(cont_act, -0.98, 0.98)).astype(np.float32)
                cont_logp, chan_logp, val = 0.0, 0.0, 0.0
            elif self.policy_mode == "rl" and self.rl_model is not None:
                cont_act, raw_z, cont_logp, chan, chan_logp, val = self.rl_model.act_numpy(
                    seq, topo, allow_opp=allow_opp, deterministic=self.rl_deterministic
                )
            else:
                return original, tier

            if not self.channel_decided:
                self.channel_decided = True
                self.channel_choice = int(chan) if allow_opp else 0

            self.current_cont_act = cont_act
            self.last_rl_tick = tick
            infer_ms = (perf_counter() - t0) * 1000.0
            self.rl_infer_ms.append(infer_ms)

            # Record transition for GPU PPO
            gate_crossed = (along >= float(portal.exit) + 2.0) and not self.crossed_milestone
            if gate_crossed:
                self.crossed_milestone = True
            self.rl_trace.append(dict(
                tick=tick,
                seq=seq,
                topo=topo,
                cont_act=cont_act.copy(),
                raw_z=raw_z.copy(),
                cont_logp=float(cont_logp),
                chan=int(self.channel_choice),
                chan_mask=1.0 if allow_opp else 0.0,
                chan_logp=float(chan_logp),
                value=float(val),
                s_along=along,
                milestone=gate_crossed,
                infer_ms=infer_ms,
            ))

        # Guard foreground deadline before executing safety-checked tail projection
        if not self.unbounded_planning_diagnostic and perf_counter() + 0.006 >= self.window_deadline:
            return original, tier

        if self.channel_choice == 1 and self.alt_plan is not None and not self.alt_done:
            v_scale = float(np.clip(1.05 + 0.15 * self.current_cont_act[0], 0.75, 1.18))
            chosen, label = execute_opposite_channel_safe(
                self, pack, original, tier, state, previous, tick, self.alt_plan, speed_scale=v_scale
            )
        else:
            chosen, label = execute_continuous_primary_residual(
                self, pack, original, tier, state, previous, tick, self.current_cont_act
            )

        if (chosen, label) != (original, tier):
            self.cont_applied_ticks += 1
        return chosen, label


class AsyncResidualReplayFilter(AsyncResidualFilterMixin, ContinuityReplayFilter):
    pass


class AsyncResidualWallFilter(AsyncResidualFilterMixin, ContinuityWallFilter):
    pass
