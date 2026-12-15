"""Legal anticipatory skills, opposite-channel trajectory generator, and topology-reachability features."""

from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree

from src.stage2b.motion import move_batch

from .anticipatory_policy import BASE_DIM, OBS_DIM, TOPO_DIM
from .corridor_pace import FALLBACK, Tail
from .safe_progress_exit import assess


ACTION_NAMES = (
    "NATIVE_CONTINUITY",
    "UPSTREAM_STAGE_C40",
    "UPSTREAM_PACE_125",
    "UPSTREAM_PACE_150",
    "OPPOSITE_CHANNEL_REROUTE",
)
N_ACTIONS = len(ACTION_NAMES)


def island_polygon(mapping):
    """Return the unique interior island polygon if present (map-only)."""
    islands = [
        p for p in mapping.polygons
        if (p.min(0) > 1e-9).all() and (p.max(0) < mapping.world - 1e-9).all()
    ]
    return islands[0] if len(islands) == 1 else None


def opposite_channel_geometry(shield):
    """Compute opposite-channel lateral corridor bounds purely from static map geometry."""
    portal = getattr(shield, "island", None)
    if portal is None:
        return None
    isl = island_polygon(shield.map)
    if isl is None:
        return None
    forward, normal = portal.direction, portal.normal
    isl_s_min = float((isl @ forward).min())
    isl_s_max = float((isl @ forward).max())
    isl_n_min = float((isl @ normal).min())
    isl_n_max = float((isl @ normal).max())
    walls = [
        float((p @ normal).min()) for p in shield.map.polygons
        if (p @ normal).min() > isl_n_max
        and (p @ forward).min() < isl_s_min
        and (p @ forward).max() > isl_s_max
    ]
    if not walls:
        return None
    outer_wall = min(walls)
    width = outer_wall - isl_n_max
    padding = shield.radius + shield.cfg["safety_margin"]
    if width <= 2.0 * padding + 0.05:
        return None
    alt_n = 0.50 * (isl_n_max + outer_wall)
    return dict(
        forward=forward, normal=normal,
        isl_s_min=isl_s_min, isl_s_max=isl_s_max,
        isl_n_min=isl_n_min, isl_n_max=isl_n_max,
        outer_wall=outer_wall, width=width, alt_n=alt_n,
    )


def primary_channel_width(shield, portal):
    """Estimate primary-channel lateral width from static map polygons (map-only)."""
    if portal is None:
        return 4.0
    lanes = getattr(portal, "lanes", None)
    if lanes is not None and len(lanes) >= 2:
        return float(lanes[-1] - lanes[0]) + 2.0 * (shield.radius + shield.cfg["safety_margin"])
    return 3.0


# Map-geometry-only cache (never keyed by layout ID or branch!)
_SHOOT_ALT_CACHE = {}


def shoot_opposite_channel_route(shield, state, previous, max_hdg=1.80):
    """Fast exact rate-limited shooting into the opposite channel (strictly map-only & <12ms)."""
    geom = opposite_channel_geometry(shield)
    if geom is None:
        return None
    forward, normal = geom["forward"], geom["normal"]
    isl_s_min, isl_s_max = geom["isl_s_min"], geom["isl_s_max"]
    isl_n_max, outer_wall = geom["isl_n_max"], geom["outer_wall"]
    alt_n_center = geom["alt_n"]
    s0, n0 = float(state[:2] @ forward), float(state[:2] @ normal)
    # Kinematic entry clearance required for async rate-limited 90-deg turn:
    # R_min (1/kmax=1.54m) + curvature ramp (~0.25m) + vehicle pad & async buffer (~1.11m) = 2.90m.
    if isl_s_min - s0 < 2.90:
        return None
    sg = float(shield.goal @ forward)

    cache_key = (
        round(isl_s_min, 3), round(isl_s_max, 3), round(isl_n_max, 3), round(outer_wall, 3),
        round(s0, 2), round(n0, 2), round(float(state[2]), 2), round(float(state[3]), 2),
        round(sg, 2), round(max_hdg, 2),
    )
    if cache_key in _SHOOT_ALT_CACHE:
        return _SHOOT_ALT_CACHE[cache_key]

    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    s_exit = min(sg - 2.0, isl_s_max + 4.8)
    cfg = shield.cfg
    dt, vmax, kmax = cfg["dt"], cfg["vmax"], cfg["kmax"]
    bounds_fn = shield.bounds

    # Fully vectorized batched rollout across (alt_n, t_turn1, t_straight) -> ~12ms even on cold start!
    alt_ns = np.array([0.54 * isl_n_max + 0.46 * outer_wall, alt_n_center])
    t1s = np.arange(10, 28, 2)
    tss = np.arange(0, 33, 2)
    ag, t1g, tsg = (g.ravel() for g in np.meshgrid(alt_ns, t1s, tss, indexing="ij"))
    M = len(ag)
    T_max = 152

    best = None
    for v_turn, v_diag in ((1.75, 1.95), (1.55, 1.90), (1.35, 1.75), (1.15, 1.55), (0.95, 1.35)):
        paths = np.empty((T_max + 1, M, 4))
        ctrls = np.empty((T_max, M, 2))
        paths[0] = state
        u = np.broadcast_to(previous, (M, 2)).copy()
        aligned_step = np.full(M, -1, dtype=int)
        done_step = np.full(M, -1, dtype=int)

        for step in range(T_max):
            q = paths[step]
            dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
            in_t1 = step < t1g
            in_ts = (step >= t1g) & (step < t1g + tsg)
            newly_aligned = (aligned_step < 0) & (step >= t1g + tsg) & (side * dh <= 0.03) & (np.abs(u[:, 1]) < 0.20)
            aligned_step = np.where(newly_aligned, step, aligned_step)
            in_cruise = aligned_step >= 0

            v_tgt = np.where(in_t1, v_turn, np.where(in_ts, v_diag, np.where(in_cruise, vmax, v_turn)))
            a_req = 2.5 * (v_tgt - q[:, 3])
            k_t2 = np.where(side * dh > 0.28, -side * kmax, -2.8 * dh)
            off_c = alt_n_center - (q[:, :2] @ normal)
            k_cr = 2.0 * side * off_c - 2.4 * np.sin(dh)
            k_req = np.where(in_t1, side * kmax, np.where(in_ts, 0.0, np.where(in_cruise, k_cr, k_t2)))

            u = np.clip(np.c_[a_req, k_req], *bounds_fn(u))
            ctrls[step] = u
            paths[step + 1] = move_batch(q, u, dt, vmax)
            reached = (done_step < 0) & in_cruise & ((paths[step + 1, :, :2] @ forward) >= s_exit)
            done_step = np.where(reached, step + 1, done_step)
            if np.all((done_step >= 0) | ((aligned_step < 0) & (step >= t1g + tsg + 62))):
                break

        cand_ids = np.flatnonzero((aligned_step > 0) & (done_step > 0))
        if not len(cand_ids):
            continue
        n_at_align = np.array([float(paths[aligned_step[i], i, :2] @ normal) for i in cand_ids])
        cand_ids = cand_ids[np.abs(n_at_align - ag[cand_ids]) <= 0.16]
        if not len(cand_ids):
            continue
        cand_ids = cand_ids[np.argsort(done_step[cand_ids])]

        tier_best = None
        for cid in cand_ids[:12]:
            tot = int(done_step[cid])
            tt = int(aligned_step[cid])
            poses_arr = paths[:tot + 1, cid]
            ctrls_arr = ctrls[:tot, cid]
            dhs = ((poses_arr[:tt + 1, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
            peak_hdg = float(np.max(side * dhs))
            if peak_hdg > max_hdg:
                continue
            in_opp = ((poses_arr[:, :2] @ forward > isl_s_min)
                      & (poses_arr[:, :2] @ forward < isl_s_max)
                      & (poses_arr[:, :2] @ normal > isl_n_max)).any()
            if not in_opp:
                continue
            clr = float(shield.static_margin(poses_arr[:, :2]).min())
            net_clr = clr - 0.5 * dt * float(poses_arr[:, 3].max())
            if net_clr >= 0.02:
                score = (-len(poses_arr), min(net_clr, 0.12), clr)
                if tier_best is None or score > tier_best[0]:
                    arc = np.r_[0.0, np.linalg.norm(np.diff(poses_arr[:, :2], axis=0), axis=1).cumsum()]
                    tier_best = (score, dict(
                        poses=poses_arr.copy(), ctrls=ctrls_arr.copy(), arc=arc, tree=cKDTree(poses_arr[:, :2]),
                        clr=clr, net_clr=net_clr, turn_ticks=tt, total_ticks=len(poses_arr),
                        isl_s_max=isl_s_max, s_exit=s_exit, alt_n=alt_n_center, v_turn=v_turn, max_hdg=peak_hdg,
                    ))
        if tier_best is not None:
            best = tier_best
            break

    plan = None if best is None else best[1]
    _SHOOT_ALT_CACHE[cache_key] = plan
    return plan


def accept_anticipatory_tail(shield, pack, original, tier, state, tail, floor, maneuver="anticipatory_rl", **ctx):
    """Safely commit a verified anticipatory tail under original safety & admission semantics."""
    if tier not in ("invariant", "finite_only", FALLBACK):
        return original, tier
    current = pack["controls"][0, original]
    chosen, label = shield.use_tail(pack, tier, floor, tail)
    shield.continuity_dispatch = None
    shield.recovery_event = dict(
        kind="anticipatory_rl", selected=True, maneuver=maneuver,
        original_input=current.copy(), new_input=tail.inputs[0].copy(),
        incumbent_tier=tier, selected_tier=label,
        margin_m=float(tail.adjusted.min()), span=int(tail.span), incumbent_span=int(floor),
        input_changed=not np.allclose(tail.inputs[0], current, atol=1e-8, rtol=0.0),
        application_state=state.copy(), **ctx,
    )
    return chosen, label


def extract_obs_and_mask(shield, tier, queue_info=None, alt_plan=None):
    """Build 40-dim legal observation (22 base + 18 topology/reachability) and 5-action mask.

    Strictly uses ONLY static map geometry, ego state/previous input, causal queue stats,
    and legal belief support (NO branch ID, NO layout ID, NO hidden target truth).
    """
    state, previous = shield.application
    cfg = shield.cfg
    belief = shield.legal_support
    tick = int(belief.tick)
    period = int(cfg["target_period_steps"])
    vmax, kmax = float(cfg["vmax"]), float(cfg["kmax"])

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
    # Mirror-invariant relative heading and curvature in corridor frame (invariant to side=+1/-1!)
    dh = side * float(((state[2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi)
    k_signed = side * float(previous[1])
    v = float(state[3])

    # Legal target support stats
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

    pending_cnt = 0.0 if queue_info is None else float(queue_info[0])
    delay_ms = 100.0 if queue_info is None else float(queue_info[1])
    tier_code = 1.0 if tier == "invariant" else (0.0 if tier == "finite_only" else -1.0)

    base = np.array([
        np.clip((sg - s) / 20.0, -1.0, 2.0),
        np.clip((n - lane0) / 3.0, -2.5, 2.5),
        np.sin(dh),
        np.cos(dh),
        v / vmax,
        np.clip(float(previous[0]) / 2.0, -1.5, 1.5),
        np.clip(k_signed / kmax, -1.5, 1.5),
        min(tick / 350.0, 1.5),
        np.sin(2.0 * np.pi * phase),
        np.cos(2.0 * np.pi * phase),
        detected_ever,
        last_det,
        retreat_obs,
        approach_obs,
        occupied,
        np.log1p(len(active)) / 6.0,
        np.clip((min_sup_s - s) / 10.0, -1.5, 2.0),
        np.clip(min_sup_n_dist / 6.0, 0.0, 2.0),
        np.clip((mean_sup_n - n) / 6.0, -2.0, 2.0),
        np.clip(pending_cnt / 5.0, 0.0, 2.0),
        np.clip(delay_ms / 150.0, 0.0, 2.0),
        tier_code,
    ], dtype=np.float32)

    # Topology & Reachability block (18 dims)
    has_island = 1.0 if getattr(shield, "island", None) is not None else 0.0
    has_portal = 1.0 if portal is not None else 0.0
    has_recess = 1.0 if (has_portal > 0.5 and has_island < 0.5) else 0.0

    opp_geom = opposite_channel_geometry(shield) if has_island > 0.5 else None
    opp_exists = 1.0 if opp_geom is not None else 0.0
    opp_width = opp_geom["width"] if opp_geom is not None else 0.0
    opp_feasible = 1.0 if (opp_exists > 0.5 and alt_plan is not None) else 0.0
    opp_eta = (alt_plan["total_ticks"] / 120.0) if opp_feasible > 0.5 else 1.5
    opp_clr = (alt_plan["clr"] / 0.5) if opp_feasible > 0.5 else 0.0

    if portal is not None:
        p_entry = float(portal.entry)
        p_exit = float(portal.exit)
        p_len = max(0.0, p_exit - p_entry)
        p_width = primary_channel_width(shield, portal)
    else:
        p_entry = s
        p_exit = sg
        p_len = 0.0
        p_width = 4.0

    # Kinematic stopping distance along forward axis
    stop_dist = (v * v) / max(0.5, 2.0 * abs(float(cfg["amin"]))) + v * float(cfg["dt"])
    proj_stop_s = s + stop_dist * max(0.0, np.cos(dh))
    stop_to_exit = p_exit - proj_stop_s
    sweet_err = (stop_to_exit - 2.95) / 2.0

    # Structural reachability: 3-period (45-tick) propagated legal support encroachment on primary vs opposite exit
    enclosure = float(shield.radius + cfg["target_radius"] + cfg["initial_cell_radius"] + cfg["safety_margin"])
    spill_gap = (min_sup_s - p_exit) / 3.0 if has_portal > 0.5 else 1.0
    prim_blocked = 0.0
    opp_blocked = 0.0
    if has_portal > 0.5 and len(active):
        rc_key = (id(graph), id(shield.map), round(p_exit, 3), active.tobytes())
        rc_prev = getattr(shield, "_reach_block_cache", None)
        if rc_prev is not None and rc_prev[0] == rc_key:
            prim_blocked, opp_blocked = rc_prev[1]
        else:
            turn_rad = np.deg2rad(float(cfg["target_max_turn_deg"]))
            succ = active
            for _ in range(3):
                succ = graph.turn_successors(succ, turn_rad)
                if not len(succ):
                    break
            if len(succ):
                pts3 = graph.positions(succ, 0.5)
                p_exit_pt = p_exit * forward + lane0 * normal
                d_prim = np.linalg.norm(pts3 - p_exit_pt, axis=1)
                prim_blocked = float((d_prim <= enclosure + 1.25).mean())
                if opp_geom is not None:
                    o_exit_pt = opp_geom["isl_s_max"] * forward + opp_geom["alt_n"] * normal
                    d_opp = np.linalg.norm(pts3 - o_exit_pt, axis=1)
                    opp_blocked = float((d_opp <= enclosure + 1.25).mean())
                else:
                    opp_blocked = 1.0
            shield._reach_block_cache = (rc_key, (prim_blocked, opp_blocked))
    reach_adv = opp_blocked - prim_blocked

    topo = np.array([
        has_island,
        has_recess,
        has_portal,
        np.clip((p_entry - s) / 10.0, -2.0, 2.0),
        np.clip((p_exit - s) / 10.0, -2.0, 2.0),
        np.clip(p_len / 6.0, 0.0, 2.0),
        np.clip(p_width / 4.0, 0.0, 2.0),
        opp_exists,
        np.clip(opp_width / 4.0, 0.0, 2.0),
        opp_feasible,
        np.clip(opp_eta, 0.0, 2.0),
        np.clip(opp_clr, 0.0, 2.0),
        np.clip(stop_to_exit / 5.0, -2.0, 2.0),
        np.clip(sweet_err, -2.0, 2.0),
        np.clip(spill_gap, -2.0, 2.0),
        prim_blocked,
        opp_blocked,
        reach_adv,
    ], dtype=np.float32)

    obs = np.concatenate([base, topo], axis=0)
    assert len(base) == BASE_DIM and len(topo) == TOPO_DIM and len(obs) == OBS_DIM

    # Action feasibility mask (strictly legal!)
    mask = np.ones(N_ACTIONS, dtype=np.float32)
    # Upstream pacing only meaningful when portal exists & not yet past exit
    if has_portal < 0.5 or s >= p_exit - 1.2 or detected_ever > 0.5:
        mask[1] = 0.0
        mask[2] = 0.0
        mask[3] = 0.0
    # C40 pre-entry kinematic stop-horizon guard is specific to island portals (two_channels)
    if has_island < 0.5:
        mask[1] = 0.0
    # Opposite-channel rerouting only valid before island entry when static opposite route exists
    if opp_feasible < 0.5 or s >= (opp_geom["isl_s_min"] - 0.8 if opp_geom else 0.0):
        mask[4] = 0.0
    return obs, mask


def execute_upstream_stage_c40(shield, pack, original, tier, state, previous, tick):
    """Action 1: Verified C40 one-sided upstream kinematic stop-horizon guard before portal entry."""
    portal = shield.island or shield.portal
    if portal is None or shield.legal_support.detected_ever or getattr(shield, "progress_observed_retreat", False):
        return original, tier
    if (shield.recovery_event or {}).get("kind") in ("corridor_window", "safe_progress_continuity", "safe_progress"):
        return original, tier
    forward, normal = portal.direction, portal.normal
    along = float(state[:2] @ forward)
    if tick > 60 or along >= float(portal.entry):
        return original, tier
    v = float(state[3])
    # Exact verified C40 parameters: kin_a_eff=1.20, kin_lag_s=0.35, kin_d_exit=2.70, kin_v_trim=0.80
    proj_stop = along + (v * v) / (2.0 * 1.20) + 0.35 * v
    s_cap = float(portal.exit) - 2.70
    if proj_stop <= s_cap:
        return original, tier
    cfg = shield.cfg
    current = pack["controls"][0, original]
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    lane_n = float(portal.lanes[0])
    v_target = 0.80
    off0 = lane_n - float(state[:2] @ normal)
    dh0 = ((state[2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
    a_des = min(float(2.2 * (v_target - v)), float(current[0]))
    k_des = float(2.2 * side * off0 - 2.2 * np.sin(dh0))
    low, high = shield.bounds(previous)
    clipped_des = np.clip([a_des, k_des], low, high)

    a_vals = np.unique(np.clip([clipped_des[0], 0.5 * (clipped_des[0] + current[0]), cfg["amin"]], low[0], high[0]))
    k_vals = np.unique(np.clip([clipped_des[1], 0.5 * (clipped_des[1] + current[1]), current[1]], low[1], high[1]))
    cuts = [1, 4, 8, shield.brake_tick]
    ag, kg, cg = (g.ravel() for g in np.meshgrid(a_vals, k_vals, cuts, indexing="ij"))
    n = len(ag)
    paths = np.empty((shield.steps + 1, n, 4))
    controls = np.empty((shield.steps, n, 2))
    paths[0] = state
    last = np.broadcast_to(previous, (n, 2))
    for step in range(shield.steps):
        if step == 0:
            last = np.clip(np.c_[ag, kg], *shield.bounds(last))
        else:
            q = paths[step]
            off = lane_n - (q[:, :2] @ normal)
            dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
            k_req = 2.2 * side * off - 2.2 * np.sin(dh)
            a_req = np.where(step >= cg, cfg["amin"], 2.2 * (v_target - q[:, 3]))
            last = np.clip(np.c_[a_req, k_req], *shield.bounds(last))
        controls[step] = last
        paths[step + 1] = move_batch(paths[step], last, cfg["dt"], cfg["vmax"])

    full, margin, adjusted, spans, floor, terminal, valid = assess(shield, pack, original, tier, paths, controls, tick)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return original, tier
    err = np.linalg.norm((controls[0, ids] - clipped_des) / np.array([1.2, 0.35]), axis=1)
    j = int(ids[np.lexsort((-margin[ids], -spans[ids], err))[0]])
    if np.allclose(controls[0, j], current, atol=1e-8, rtol=0.0):
        return original, tier
    tail = Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
    return accept_anticipatory_tail(shield, pack, original, tier, state, tail, floor, maneuver="upstream_stage_c40")


def execute_upstream_pace(shield, pack, original, tier, state, previous, tick, v_cap):
    """Actions 2 & 3: Upstream pre-risk speed regulation along primary lane."""
    portal = shield.island or shield.portal
    if portal is None or shield.legal_support.detected_ever:
        return original, tier
    if (shield.recovery_event or {}).get("kind") in ("corridor_window", "safe_progress_continuity", "safe_progress"):
        return original, tier
    forward, normal = portal.direction, portal.normal
    along = float(state[:2] @ forward)
    if along >= float(portal.exit) - 1.5:
        return original, tier
    if state[3] <= v_cap and pack["path"][1, original, 3] <= v_cap + 0.05:
        return original, tier
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    lane_n = float(portal.lanes[0])
    cfg = shield.cfg
    cuts = [1, 5, 11, shield.brake_tick]
    speeds = [max(0.2, v_cap - 0.35), v_cap]
    cut_g, vg = (g.ravel() for g in np.meshgrid(cuts, speeds, indexing="ij"))
    n = len(cut_g)
    paths = np.empty((shield.steps + 1, n, 4))
    controls = np.empty((shield.steps, n, 2))
    paths[0] = state
    last = np.broadcast_to(previous, (n, 2))
    for step in range(shield.steps):
        q = paths[step]
        off = lane_n - (q[:, :2] @ normal)
        dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
        k_req = 1.6 * side * off - 2.2 * np.sin(dh)
        a_req = np.where(step >= cut_g, cfg["amin"], 2.2 * (vg - q[:, 3]))
        last = np.clip(np.c_[a_req, k_req], *shield.bounds(last))
        controls[step] = last
        paths[step + 1] = move_batch(q, last, cfg["dt"], cfg["vmax"])
    full, margin, adjusted, spans, floor, terminal, valid = assess(shield, pack, original, tier, paths, controls, tick)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return original, tier
    v_err = np.abs(paths[min(5, shield.steps), ids, 3] - v_cap)
    n_err = np.abs((paths[min(5, shield.steps), ids, :2] @ normal) - lane_n)
    score = 2.0 * full[ids].astype(float) - 1.5 * v_err - 1.5 * n_err
    j = int(ids[np.lexsort((-margin[ids], -spans[ids], -score))[0]])
    tail = Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
    return accept_anticipatory_tail(shield, pack, original, tier, state, tail, floor, maneuver=f"upstream_pace_{int(round(v_cap*100))}")


def execute_opposite_channel(shield, pack, original, tier, state, previous, tick, plan):
    """Action 4: Track exact rate-limited opposite-channel shooting route under safety shield."""
    if plan is None or shield.island is None:
        return original, tier
    along = float(state[:2] @ shield.island.direction)
    if along >= plan["s_exit"] - 0.8:
        return original, tier
    cfg = shield.cfg
    poses, ctrls, arc, tree = plan["poses"], plan["ctrls"], plan["arc"], plan["tree"]
    _, idx = tree.query(state[:2])
    s_now = arc[idx]
    cuts = np.unique([1, 5, 11, shield.brake_tick])
    scales = [0.65, 1.0]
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

    full, margin, adjusted, spans, floor, terminal, valid = assess(shield, pack, original, tier, paths, controls, tick)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return original, tier
    e_mid, i_mid = tree.query(paths[min(10, shield.steps), ids, :2])
    e_end, i_end = tree.query(paths[-1, ids, :2])
    prog = 0.70 * (arc[i_mid] - s_now) + 0.30 * (arc[i_end] - s_now) - 4.0 * e_mid - 2.0 * e_end
    j = int(ids[np.lexsort((-margin[ids], -spans[ids], -prog))[0]])
    tail = Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
    return accept_anticipatory_tail(shield, pack, original, tier, state, tail, floor, maneuver="opposite_channel")
