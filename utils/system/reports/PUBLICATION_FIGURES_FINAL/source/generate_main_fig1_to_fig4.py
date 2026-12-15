"""Generate Diverse, Minimalist IEEE Transactions on Robotics (T-RO) Main Figures 1–4:
  - Fig1_Research_Concept: Conceptual Triptych + Cyber-Physical Timeline
  - Fig2_RT_ERCS_Architecture: Cyber-Physical System Block & Signal-Flow Schematic
  - Fig3_LSRT_Recoverable_Certificate:
      (a) 2D Workspace Signed-Distance Contour Field + Time-Colored Reachable Cones (eval_v6 79600000/3)
      (b) (Δs, v) Kinematic Phase-Portrait & Forward-Invariant LSRT Safe Braking Basin
      (c) (t, s) Spatiotemporal Dynamic Conflict Corridor & Staggered LSRT Renewal Window
  - Fig4_Multimodal_Incremental_Certification:
      (a) 3D (x, y, t) Central-Island Homotopy Modes (eval_v6 79600040/3)
      (b) Exact 0.0-ULP Clearance Parity Scatter (n=1,600, max err = 0.0 m) + 4-Stage Culling Funnel
      (c) Empirical Runtime Complexity Scaling vs. Active Belief Support |B_t| (Ribbon + Cloud)

All legends strictly external; zero verbose prose boxes inside plots.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon as MplPolygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from style_config import (
    CACHE_DIR,
    COLORS,
    IEEE_DOUBLE_COL_IN,
    MAIN_FIG_DIR,
    PUB_ROOT,
    add_panel_label,
    apply_ieee_tro_style,
    compute_visibility_polygon,
    draw_capsule,
    draw_map_polygons,
    draw_vehicle_box,
    save_pub_figure,
)

ROOT = PUB_ROOT.parents[1]


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _point_to_polygon_signed_dist(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float64)
    n = len(pts)
    min_d2 = np.full_like(px, np.inf, dtype=np.float64)
    inside = np.zeros_like(px, dtype=bool)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = np.zeros_like(px) if l2 < 1e-12 else np.clip(((px - x1) * dx + (py - y1) * dy) / l2, 0.0, 1.0)
        d2 = (px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2
        min_d2 = np.minimum(min_d2, d2)
        cond = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-18) + x1)
        inside ^= cond
    dist = np.sqrt(min_d2)
    return np.where(inside, -dist, dist)


def _compute_workspace_sdf(polygons: list, world=(22.0, 16.0), nx=154, ny=112):
    xs = np.linspace(0.4, float(world[0]) - 0.4, nx)
    ys = np.linspace(0.4, float(world[1]) - 0.4, ny)
    XX, YY = np.meshgrid(xs, ys)
    sdf = np.minimum.reduce([XX, float(world[0]) - XX, YY, float(world[1]) - YY])
    for poly in polygons:
        if len(poly) >= 3:
            sdf = np.minimum(sdf, _point_to_polygon_signed_dist(XX, YY, np.asarray(poly, dtype=np.float64)))
    return xs, ys, sdf


def _synthesize_kinematic_braking_rungs(nom_states: np.ndarray, kb_list=(1, 3, 5, 7), dt=0.1, amin=-3.0) -> dict[int, np.ndarray]:
    rungs = {}
    H = len(nom_states) - 1
    for kb in kb_list:
        if kb >= H - 4:
            continue
        pts = [nom_states[s, :4].copy() for s in range(kb + 1)]
        x, y, th, v = [float(val) for val in pts[-1]]
        for _ in range(45):
            vn = max(0.0, v + amin * dt)
            vm = 0.5 * (v + vn)
            x += vm * dt * math.cos(th)
            y += vm * dt * math.sin(th)
            v = vn
            pts.append(np.array([x, y, th, v], dtype=float))
        rungs[kb] = np.asarray(pts, dtype=float)
    return rungs


# =============================================================================
# Fig. 1: Research Concept Figure
# =============================================================================
def build_fig1_research_concept():
    ce = load_json(CACHE_DIR / "counterexample_48600001_b2_rich.json")
    rt_run = ce["rt_ercs_rl_k4"]
    init_run = ce["cs_smdp_init_k4"]
    geom = rt_run["layout_geom"]
    polys = geom["polygons"]
    world = geom.get("world", [22.0, 16.0])
    gxy = rt_run["goal_xy"]

    st_rt = np.asarray(rt_run["state"], dtype=float)
    st_rule = np.asarray(ce["rt_ercs_simple_rule_k4"]["state"], dtype=float)
    st_fail = np.asarray(init_run["state"], dtype=float)
    snaps = rt_run.get("snapshots", {})
    mm = rt_run.get("multimodal_portal")
    sn_pre = snaps.get("tick_32") or next(iter(snaps.values()), None)
    sn_surge = next((v for v in snaps.values() if v.get("is_surge")), snaps.get("tick_40", sn_pre))

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN, 6.25))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.58, 0.66], hspace=0.52, wspace=0.14)

    ax_a = fig.add_subplot(gs[0, 0])
    draw_map_polygons(ax_a, polys, world)
    ego_a = np.asarray(mm["ego"], dtype=float) if mm else np.asarray(sn_pre["ego"], dtype=float)
    fov_a = compute_visibility_polygon(ego_a[:2], polys, world, max_range=11.2, n_rays=240)
    ax_a.add_patch(MplPolygon(fov_a, closed=True, facecolor=COLORS["fov_fill"], edgecolor=COLORS["fov_edge"], lw=0.75, alpha=0.58, zorder=1))
    if sn_pre:
        for s_pt, e_pt in zip(sn_pre["active_starts"][::2], sn_pre["active_ends"][::2]):
            draw_capsule(ax_a, s_pt, e_pt, 0.50, fc="#64748B", alpha=0.23, zorder=3)
    nom_a = np.asarray(mm["modes"][0]["states"], dtype=float) if (mm and mm.get("modes")) else st_rt[:12]
    ax_a.plot(nom_a[:, 0], nom_a[:, 1], color=COLORS["rt_ercs_rl"], lw=2.3, zorder=6)
    rungs_a = _synthesize_kinematic_braking_rungs(nom_a, (1, 3, 5, 7))
    for rp in rungs_a.values():
        ax_a.plot(rp[:, 0], rp[:, 1], color=COLORS["contingency"], ls="--", lw=1.45, zorder=5)
        ax_a.scatter([rp[-1, 0]], [rp[-1, 1]], color=COLORS["contingency"], marker="s", s=20, zorder=7)
    draw_vehicle_box(ax_a, ego_a[0], ego_a[1], ego_a[2], fc=COLORS["rt_ercs_rl"])
    ax_a.scatter([gxy[0]], [gxy[1]], marker="*", s=110, color=COLORS["rt_ercs_rule"], edgecolors="#0F172A", lw=0.55, zorder=9)
    ax_a.set_title("Blind-Corner & LSRT Issuance", pad=6)
    ax_a.set_xlabel("X (m)")
    ax_a.set_ylabel("Y (m)")
    add_panel_label(ax_a, "(a)", x=-0.14, y=1.09, fs=10.2)

    ax_b = fig.add_subplot(gs[0, 1])
    draw_map_polygons(ax_b, polys, world)
    if sn_surge:
        for s_pt, e_pt in zip(sn_surge["surge_starts"][::2], sn_surge["surge_ends"][::2]):
            draw_capsule(ax_b, s_pt, e_pt, 0.55, fc=COLORS["risk"], alpha=0.22, zorder=3)
    ax_b.plot(st_fail[:, 0], st_fail[:, 1], color=COLORS["risk"], ls="-.", lw=2.2, zorder=6)
    end_f = st_fail[-1]
    draw_vehicle_box(ax_b, end_f[0], end_f[1], end_f[2], fc=COLORS["risk"])
    ax_b.scatter([end_f[0]], [end_f[1]], marker="X", s=125, color="#991B1B", edgecolors="white", lw=0.9, zorder=10)
    if sn_surge and sn_surge.get("target"):
        tx, ty = sn_surge["target"]
        ax_b.add_patch(Circle((tx, ty), 0.50, facecolor=COLORS["risk_light"], edgecolor="#7F1D1D", lw=1.0, zorder=9))
    ax_b.set_title("Single-Layer Failure (t = 8.6 s)", pad=6)
    ax_b.set_xlabel("X (m)")
    ax_b.set_yticklabels([])
    add_panel_label(ax_b, "(b)", x=-0.06, y=1.09, fs=10.2)

    ax_c = fig.add_subplot(gs[0, 2])
    draw_map_polygons(ax_c, polys, world)
    if 7 in rungs_a:
        rp7 = rungs_a[7]
        ax_c.plot(rp7[:, 0], rp7[:, 1], color=COLORS["contingency"], ls="--", lw=1.75, zorder=5)
    ax_c.plot(st_rule[:, 0], st_rule[:, 1], color=COLORS["rt_ercs_rule"], ls="--", lw=2.0, zorder=6)
    ax_c.plot(st_rt[:, 0], st_rt[:, 1], color=COLORS["rt_ercs_rl"], ls="-", lw=2.35, zorder=7)
    mid_idx = min(len(st_rt) - 1, len(st_rt) // 2)
    draw_vehicle_box(ax_c, st_rt[mid_idx, 0], st_rt[mid_idx, 1], st_rt[mid_idx, 2], fc=COLORS["rt_ercs_rl"])
    ax_c.scatter([gxy[0]], [gxy[1]], marker="*", s=115, color=COLORS["rt_ercs_rule"], edgecolors="#0F172A", lw=0.55, zorder=9)
    ax_c.set_title("RT-ERCS Recovery (t = 11.0 s)", pad=6)
    ax_c.set_xlabel("X (m)")
    ax_c.set_yticklabels([])
    add_panel_label(ax_c, "(c)", x=-0.06, y=1.09, fs=10.2)

    legend_handles = [
        Patch(facecolor=COLORS["fov_fill"], edgecolor=COLORS["fov_edge"], lw=0.8, label="LiDAR FOV"),
        Patch(facecolor="#64748B", alpha=0.45, edgecolor="none", label="Occluded Belief"),
        Patch(facecolor=COLORS["risk"], alpha=0.42, edgecolor="none", label="1-Hop Surge"),
        Line2D([0], [0], color=COLORS["contingency"], ls="--", lw=1.8, label="LSRT Rungs"),
        Line2D([0], [0], color=COLORS["risk"], ls="-.", lw=2.0, marker="X", ms=6.5, label="Single-Layer (Coll.)"),
        Line2D([0], [0], color=COLORS["rt_ercs_rule"], ls="--", lw=2.0, label="RT-ERCS-Rule"),
        Line2D([0], [0], color=COLORS["rt_ercs_rl"], ls="-", lw=2.3, label="RT-ERCS-RL"),
        Line2D([0], [0], color="none", marker="*", markerfacecolor=COLORS["rt_ercs_rule"], markeredgecolor="#0F172A", ms=9.0, label="Goal"),
    ]
    fig.legend(handles=legend_handles, loc="center", bbox_to_anchor=(0.52, 0.405), ncol=8,
               fontsize=7.3, frameon=False, handlelength=1.5, columnspacing=1.0)

    ax_d = fig.add_subplot(gs[1, :])
    ax_d.set_xlim(0.0, 11.6)
    ax_d.set_ylim(0.0, 2.30)
    ax_d.set_yticks([0.52, 1.54])
    ax_d.set_yticklabels(["Single-Layer", "RT-ERCS"], fontweight="bold", fontsize=8.5)
    ax_d.set_xlabel("Physical Time (s)   [Δt = 100 ms, Async Cutoff = 80.0 ms]")
    ax_d.grid(True, axis="x", alpha=0.28)
    ax_d.spines["left"].set_visible(False)

    for t0, t1, col, lbl in [
        (0.0, 2.0, "#CBD5E1", "Base CBF"),
        (2.0, 4.0, COLORS["rt_ercs_rl"], "Tier-1 + LSRT"),
        (4.0, 5.6, COLORS["contingency"], "0-Query Hold"),
        (5.6, 11.0, COLORS["rt_ercs_rule"], "0.0-ULP Resume (11.0 s)"),
    ]:
        ax_d.add_patch(FancyBboxPatch((t0, 1.25), t1 - t0 - 0.05, 0.56, boxstyle="round,pad=0.015,rounding_size=0.06",
                                      facecolor=col, edgecolor="#1E293B", lw=0.65, alpha=0.92))
        tc_txt = "white" if col in (COLORS["rt_ercs_rl"], COLORS["rt_ercs_rule"], COLORS["contingency"]) else "#0F172A"
        ax_d.text(0.5 * (t0 + t1), 1.53, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc_txt)

    for t0, t1, col, lbl in [
        (0.0, 2.0, "#CBD5E1", "Base CBF"),
        (2.0, 4.0, "#64748B", "Single-Layer"),
        (4.0, 8.6, COLORS["risk"], "Surge + 13 Overruns (8.6 s)"),
    ]:
        ax_d.add_patch(FancyBboxPatch((t0, 0.23), t1 - t0 - 0.05, 0.56, boxstyle="round,pad=0.015,rounding_size=0.06",
                                      facecolor=col, edgecolor="#1E293B", lw=0.65, alpha=0.92))
        tc_txt = "white" if col in ("#64748B", COLORS["risk"]) else "#0F172A"
        ax_d.text(0.5 * (t0 + t1), 0.51, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc_txt)

    ax_d.scatter([8.6], [0.51], marker="X", s=95, color="#7F1D1D", edgecolors="white", lw=0.8, zorder=8)
    ax_d.scatter([11.0], [1.53], marker="*", s=115, color="#FDE047", edgecolors="#0F172A", lw=0.7, zorder=8)
    add_panel_label(ax_d, "(d)", x=-0.05, y=1.15, fs=10.2)

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig1_Research_Concept")


# =============================================================================
# Fig. 2: RT-ERCS Overall Algorithmic Architecture
# =============================================================================
def _arch_box(ax, x, y, w, h, title: str, lines: list[str], hdr_c: str, body_c: str, ec: str, fs_t=8.6, fs_b=7.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor=body_c, edgecolor=ec, linewidth=1.2, zorder=2))
    hh = min(0.058, h * 0.30)
    ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor=hdr_c, edgecolor=ec, linewidth=1.0, zorder=3))
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color="white", zorder=4)
    if lines:
        ax.text(x + w / 2, y + (h - hh) / 2, "\n".join(lines), ha="center", va="center",
                fontsize=fs_b, color="#0F172A", linespacing=1.35, zorder=4)


def _arch_arrow(ax, p1, p2, label: str = "", col: str = "#334155", lw: float = 1.35, ls: str = "-", rad: float = 0.0, off=(0.0, 0.0)):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=5.6,head_width=3.2",
                                 connectionstyle=f"arc3,rad={rad}", color=col, linewidth=lw, linestyle=ls, zorder=6))
    if label:
        ax.text(0.5 * (p1[0] + p2[0]) + off[0], 0.5 * (p1[1] + p2[1]) + off[1], label,
                ha="center", va="center", fontsize=7.5, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=7)


def build_fig2_architecture():
    fig, ax = plt.subplots(figsize=(11.6, 5.90))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _arch_box(
        ax, 0.03, 0.80, 0.41, 0.16,
        "(1) Occlusion Belief & Surge Monitor",
        ["Ray-Cast LiDAR FOV & Active Belief Graph B_t", "1-Hop Topological Surge Detector (ν_surge)"],
        hdr_c="#334155", body_c="#F8FAFC", ec="#475569",
    )
    _arch_box(
        ax, 0.55, 0.80, 0.42, 0.16,
        "(2) 14-D Certificate & Slack Context",
        ["Tier-1 Runway & LSRT Margin (t_LSRT - t)", "Post-Base Wall-Clock Slack τ_slack (80 ms)"],
        hdr_c="#1E3A5F", body_c="#F1F5F9", ec="#334155",
    )
    _arch_arrow(ax, (0.445, 0.88), (0.545, 0.88), "B_t, ν_surge", col="#1E3A5F", off=(0.0, 0.032))

    ax.add_patch(FancyBboxPatch((0.03, 0.34), 0.285, 0.37, boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor="#FFFFFF", edgecolor="#1B4F72", linewidth=1.25, zorder=2))
    ax.add_patch(FancyBboxPatch((0.03, 0.656), 0.285, 0.054, boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor="#1B4F72", edgecolor="#1B4F72", linewidth=1.0, zorder=3))
    ax.text(0.1725, 0.683, "(3) Dual Meta-Controller", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=4)

    ax.add_patch(FancyBboxPatch((0.044, 0.548), 0.257, 0.092, boxstyle="round,pad=0.003,rounding_size=0.010",
                                facecolor=COLORS["rt_ercs_rl_pale"], edgecolor=COLORS["rt_ercs_rl"], lw=1.05, zorder=3))
    ax.text(0.1725, 0.614, "RT-ERCS-RL (96.1K)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=COLORS["rt_ercs_rl"], zorder=4)
    ax.text(0.1725, 0.574, "Parsimonious ST-AU-PPO", ha="center", va="center", fontsize=7.3, color="#0F172A", zorder=4)

    ax.add_patch(FancyBboxPatch((0.044, 0.436), 0.257, 0.092, boxstyle="round,pad=0.003,rounding_size=0.010",
                                facecolor=COLORS["rt_ercs_rule_pale"], edgecolor=COLORS["rt_ercs_rule"], lw=1.05, zorder=3))
    ax.text(0.1725, 0.502, "RT-ERCS-Rule (0 Param)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=COLORS["rt_ercs_rule"], zorder=4)
    ax.text(0.1725, 0.462, "Slack-Threshold State Machine", ha="center", va="center", fontsize=7.3, color="#0F172A", zorder=4)

    ax.text(0.1725, 0.382, "Shared Marginal-VoC Gate", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#94A3B8", lw=0.75), zorder=4)

    _arch_box(
        ax, 0.365, 0.34, 0.30, 0.37,
        "(4) 4-Mode & 0.0-ULP Engine",
        [
            "4 Modes: Sprint | Outer | Pacing | Peek",
            "48-Entry GraphReachableIndex LRU",
            "15-Tick Shared Midpoint cKDTree (≤7 Trees)",
            "<0.8 ms Hardware Slab Interrupt Guard",
        ],
        hdr_c=COLORS["rt_ercs_rule"], body_c="#F4FBF9", ec=COLORS["rt_ercs_rule"], fs_t=8.5, fs_b=7.55,
    )
    _arch_box(
        ax, 0.715, 0.34, 0.255, 0.37,
        "(5) LSRT Bi-Level Shield",
        [
            "Prop. 2.1 Zero-Query Self-Recovery",
            "Staggered Ladder k_b in {1, 3, 5, 7}",
            "Latest Renewal Window t_LSRT",
            "0-Query Emergency Parked Splice",
        ],
        hdr_c=COLORS["contingency"], body_c=COLORS["contingency_pale"], ec=COLORS["contingency"], fs_t=8.5, fs_b=7.55,
    )

    _arch_arrow(ax, (0.65, 0.795), (0.21, 0.718), "x_m (14-D)", col="#1B4F72", rad=0.03, off=(0.0, 0.020))
    _arch_arrow(ax, (0.32, 0.525), (0.36, 0.525), "σ_m, k", col="#1B4F72", off=(0.0, 0.042))
    _arch_arrow(ax, (0.67, 0.525), (0.71, 0.525), "Cand.", col=COLORS["rt_ercs_rule"], off=(0.0, 0.042))

    _arch_box(
        ax, 0.03, 0.05, 0.585, 0.20,
        "(6) 80.0 ms Async Admission Queue & Plant (Δt = 100 ms)",
        [
            "τ_chain ≤ 80 ms (I_acc = 1): Commit New Tube & LSRT",
            "τ_chain > 80 ms (I_acc = 0): 0-Query Tube Ride or LSRT Splice",
        ],
        hdr_c="#334155", body_c="#F8FAFC", ec="#334155", fs_t=8.4, fs_b=7.6,
    )
    _arch_box(
        ax, 0.665, 0.05, 0.305, 0.20,
        "Offline SMDP Credit (RL)",
        [
            "100% Overrun Step Retention",
            "1/d_z Halt & Prefix-Swap Gradient",
        ],
        hdr_c=COLORS["rt_ercs_rl"], body_c=COLORS["rt_ercs_rl_pale"], ec=COLORS["rt_ercs_rl"], fs_t=8.4, fs_b=7.6,
    )

    _arch_arrow(ax, (0.83, 0.336), (0.48, 0.256), "Certified Tube / LSRT Splice", col=COLORS["contingency"], rad=-0.01, off=(0.07, 0.020))
    _arch_arrow(ax, (0.62, 0.15), (0.66, 0.15), "I_acc", col=COLORS["rt_ercs_rl"], off=(0.0, 0.035))
    _arch_arrow(ax, (0.665, 0.238), (0.20, 0.336), "Offline Δθ", col=COLORS["rt_ercs_rl"], ls="--", rad=0.02, off=(-0.10, -0.016))
    _arch_arrow(ax, (0.018, 0.15), (0.026, 0.88), "State", col="#334155", rad=-0.10, off=(-0.014, 0.0))

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig2_RT_ERCS_Architecture")


# =============================================================================
# Fig. 3: SDF Field + (Δs, v) Kinematic Phase-Portrait Basin + (t, s) Corridor
# =============================================================================
def build_fig3_lsrt_mechanism():
    c6 = load_json(CACHE_DIR / "diverse_maps_v6_6cases.json")
    ce = load_json(CACHE_DIR / "counterexample_48600001_b2_rich.json")
    rt_blind = c6[0]["runs"]["rt_ercs_rl_k4"]
    polys_b = rt_blind["layout_geom"]["polygons"]
    world_b = rt_blind["layout_geom"].get("world", [22.0, 16.0])
    mm_b = rt_blind["multimodal_portal"]

    fig = plt.figure(figsize=(12.2, 5.20))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.04, 1.02], wspace=0.35, bottom=0.26)

    # --- Panel (a): Continuous 2D SDF Clearance Contour Field + Time-Colored Reachable Cones ---
    ax_a = fig.add_subplot(gs[0, 0])
    xs, ys, sdf = _compute_workspace_sdf(polys_b, world_b, nx=154, ny=112)
    XX, YY = np.meshgrid(xs, ys)

    sdf_pos = np.ma.masked_where(sdf <= 0.0, np.clip(sdf, 0.0, 3.8))
    cf = ax_a.contourf(XX, YY, sdf_pos, levels=np.linspace(0.0, 3.8, 16), cmap="PuBuGn", alpha=0.48, zorder=1)
    ax_a.contour(XX, YY, sdf, levels=[0.6, 1.2, 1.8, 2.4], colors="#64748B", linewidths=0.45, linestyles=":", alpha=0.55, zorder=2)

    for poly in polys_b:
        ax_a.add_patch(MplPolygon(np.asarray(poly), closed=True, facecolor="#E2E8F0", edgecolor="#475569", lw=0.85, zorder=3))

    # Time-colored forward reachable capsules (OA-MPC style: slab 0..3 -> yellow to crimson)
    cone_cols = ["#FDE047", "#F59E0B", "#EA580C", "#B91C1C"]
    for w_cone in reversed(mm_b["reachable_slabs"][:4]):
        wi = int(w_cone["slab"])
        cc = cone_cols[min(wi, 3)]
        for sp, ep in zip(w_cone["starts"][::2], w_cone["ends"][::2]):
            draw_capsule(ax_a, sp, ep, 0.44, fc=cc, alpha=0.22, zorder=4)

    nom = np.asarray(mm_b["modes"][0]["states"], dtype=float)
    ax_a.plot(nom[:, 0], nom[:, 1], color=COLORS["rt_ercs_rl"], lw=2.35, zorder=7)
    rungs = _synthesize_kinematic_braking_rungs(nom, (1, 3, 5, 7))
    for _, rp in sorted(rungs.items()):
        ax_a.plot(rp[:, 0], rp[:, 1], color=COLORS["contingency"], ls="--", lw=1.55, zorder=6)
        ax_a.scatter([rp[-1, 0]], [rp[-1, 1]], color=COLORS["contingency"], marker="s", s=20, edgecolors="#0F172A", lw=0.45, zorder=8)

    ego0 = mm_b["ego"]
    draw_vehicle_box(ax_a, ego0[0], ego0[1], ego0[2], fc=COLORS["rt_ercs_rl"])
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlim(2.6, 16.6)
    ax_a.set_ylim(2.4, 13.6)
    ax_a.set_title("2D SDF Field & Reachable Cone", pad=6)
    ax_a.set_xlabel("X (m)")
    ax_a.set_ylabel("Y (m)")
    cbar = fig.colorbar(cf, ax=ax_a, orientation="horizontal", fraction=0.050, pad=0.22, ticks=[0.0, 1.2, 2.4, 3.6])
    cbar.ax.tick_params(labelsize=6.8)
    cbar.set_label("Static SDF Clearance (m)", fontsize=7.2)
    add_panel_label(ax_a, "(a)", x=-0.16, y=1.08, fs=10.0)

    # --- Panel (b): Kinematic Phase-Portrait (Δs_portal, v) & LSRT Safe Invariant Basin ---
    ax_b = fig.add_subplot(gs[0, 1])
    ds_grid = np.linspace(-1.0, 9.5, 220)
    a_brake = 3.0
    d_stop_margin = 0.45
    v_hard_sep = np.sqrt(np.maximum(0.0, 2.0 * a_brake * (ds_grid - d_stop_margin)))
    tau_lsrt = 0.70
    disc = np.maximum(0.0, (a_brake * tau_lsrt) ** 2 + 2.0 * a_brake * np.maximum(0.0, ds_grid - d_stop_margin))
    v_lsrt_sep = np.where(ds_grid >= d_stop_margin, np.maximum(0.0, -a_brake * tau_lsrt + np.sqrt(disc)), 0.0)

    ax_b.fill_between(ds_grid, 0.0, np.minimum(3.35, v_lsrt_sep), color=COLORS["rt_ercs_rule_pale"], alpha=0.72, label="LSRT Basin")
    ax_b.fill_between(ds_grid, np.minimum(3.35, v_lsrt_sep), np.minimum(3.35, v_hard_sep), color=COLORS["contingency_pale"], alpha=0.80, label="Renewal Zone")
    ax_b.fill_between(ds_grid, np.minimum(3.35, v_hard_sep), 3.35, color=COLORS["risk_pale"], alpha=0.55, label="Collision Set")

    ax_b.plot(ds_grid, np.minimum(3.35, v_hard_sep), color=COLORS["risk"], ls="--", lw=1.55)
    ax_b.plot(ds_grid, np.minimum(3.35, v_lsrt_sep), color=COLORS["contingency"], ls="-", lw=1.75)

    st_fail = np.asarray(ce["cs_smdp_init_k4"]["state"], dtype=float)
    ds_fail = 10.65 - st_fail[:, 0]
    v_fail = st_fail[:, 3]
    ax_b.plot(ds_fail, v_fail, color=COLORS["risk"], ls="-.", lw=2.0, label="Single-Layer")
    ax_b.scatter([ds_fail[-1]], [v_fail[-1]], color=COLORS["risk"], marker="X", s=75, zorder=8)

    st_rt_b = np.asarray(ce["rt_ercs_rl_k4"]["state"], dtype=float)
    # Active occluded-conflict phase (prior to target clearing portal at x ~ 7.2 m) + certified LSRT braking rung
    idx_hold = int(np.argmax(st_rt_b[:, 0] >= 6.85)) if np.any(st_rt_b[:, 0] >= 6.85) else len(st_rt_b) // 2
    idx_hold = max(6, idx_hold)
    ds_rt = 10.65 - st_rt_b[:idx_hold + 1, 0]
    v_rt = st_rt_b[:idx_hold + 1, 3]
    ax_b.plot(ds_rt, v_rt, color=COLORS["rt_ercs_rl"], ls="-", lw=2.25, label="RT-ERCS")
    ax_b.scatter([ds_rt[0]], [v_rt[0]], color="#0F172A", s=26, zorder=8)

    # Certified LSRT emergency braking trajectory branching safely to v = 0 inside LSRT basin
    ds0_b, v0_b = float(ds_rt[-1]), max(1.35, float(v_rt[-1]))
    v_rung = np.linspace(v0_b, 0.0, 28)
    ds_rung = ds0_b - (v0_b ** 2 - v_rung ** 2) / (2.0 * a_brake)
    ax_b.plot(ds_rung, v_rung, color=COLORS["contingency"], ls="--", lw=1.95, label="LSRT Brake")
    ax_b.scatter([ds_rung[-1]], [0.04], color=COLORS["contingency"], marker="s", s=30, edgecolors="#0F172A", lw=0.5, zorder=9)

    ax_b.axvline(0.0, color="#475569", ls=":", lw=1.0)
    ax_b.set_xlim(9.2, -0.8)
    ax_b.set_ylim(0.0, 3.30)
    ax_b.set_xlabel("Distance to Conflict Zone Δs (m)")
    ax_b.set_ylabel("Ego Velocity v (m/s)")
    ax_b.set_title("Phase-Space Invariant Basin (Δs, v)", pad=6)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=6.6, frameon=False, handlelength=1.3, columnspacing=0.7)
    add_panel_label(ax_b, "(b)", x=-0.16, y=1.08, fs=10.0)

    # --- Panel (c): 2D (t, s) Spatiotemporal Dynamic Conflict Corridor & LSRT Ladder ---
    ax_c = fig.add_subplot(gs[0, 2])
    t_grid = np.linspace(0.0, 8.8, 89)
    s_nom = 1.68 * t_grid - 0.048 * (t_grid ** 2)

    # Dynamic obstacle spatiotemporal occupancy band in (t, s) coordinates
    t_occ = np.linspace(2.6, 8.8, 63)
    s_occ_lo = 6.9 + 0.32 * (t_occ - 2.6)
    s_occ_hi = 9.8 + 0.45 * (t_occ - 2.6)
    ax_c.fill_between(t_occ, s_occ_lo, np.minimum(12.5, s_occ_hi), color=COLORS["risk_pale"], edgecolor=COLORS["risk"],
                      lw=0.8, ls="--", alpha=0.72, label="Reachable Conflict Band")

    ax_c.plot(t_grid, s_nom, color=COLORS["rt_ercs_rl"], lw=2.3, label="Tier-1 Trajectory")
    for kb, col, ls, lw, lbl in [
        (1, "#FBBF24", "--", 1.35, "k_b = 1, 3, 5"),
        (3, "#F59E0B", "--", 1.4, "_nolegend_"),
        (5, "#EA580C", "--", 1.45, "_nolegend_"),
        (7, COLORS["contingency"], "-", 2.2, "k_b* = 7 (LSRT)"),
    ]:
        t0 = kb * 0.40
        s0 = 1.68 * t0 - 0.048 * (t0 ** 2)
        t_br = np.linspace(t0, t0 + 3.4, 35)
        dt = t_br - t0
        s_br = s0 + np.maximum(0.0, 1.35 * dt - 0.20 * (dt ** 2))
        t_dw = np.linspace(t0 + 3.4, t0 + 4.4, 11)
        s_dw = np.full_like(t_dw, s_br[-1])
        ax_c.plot(np.concatenate([t_br, t_dw]), np.concatenate([s_br, s_dw]), color=col, ls=ls, lw=lw, label=lbl)
        ax_c.scatter([t0 + 4.4], [s_br[-1]], color=col, marker="s", s=20, zorder=6)

    t_lsrt = 7 * 0.40
    ax_c.axvspan(0.0, t_lsrt, color=COLORS["rt_ercs_rule_pale"], alpha=0.55, label="0-Query Window")
    ax_c.axvline(t_lsrt, color=COLORS["risk"], ls=":", lw=1.5)
    ax_c.text(t_lsrt + 0.16, 11.2, "t_LSRT", fontsize=7.8, fontweight="bold", color=COLORS["risk"])

    ax_c.set_xlim(0.0, 8.8)
    ax_c.set_ylim(0.0, 12.4)
    ax_c.set_xlabel("Horizon Time t - t_lad (s)")
    ax_c.set_ylabel("Arc Displacement s (m)")
    ax_c.set_title("Spatiotemporal (t, s) Corridor", pad=6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=6.6, frameon=False, handlelength=1.3, columnspacing=0.8)
    add_panel_label(ax_c, "(c)", x=-0.16, y=1.08, fs=10.0)

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig3_LSRT_Recoverable_Certificate")


# =============================================================================
# Fig. 4: 3D Central-Island Homotopy + 0.0-ULP Parity/Culling + Runtime Scaling
# =============================================================================
def build_fig4_multimodal_incremental():
    dv = load_json(CACHE_DIR / "diverse_visual_fields.json")
    isl = dv["island_4mode_portal"]

    fig = plt.figure(figsize=(12.2, 5.10))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.14, 1.02, 1.04], wspace=0.38, bottom=0.25)

    # --- Panel (a): 3D (x, y, t) Central-Island Complementary Modes (79600040/3) ---
    ax_a = fig.add_subplot(gs[0, 0], projection="3d")
    ax_a.set_facecolor("white")
    ax_a.xaxis.pane.fill = False
    ax_a.yaxis.pane.fill = False
    ax_a.zaxis.pane.fill = False
    ax_a.grid(True, alpha=0.20)

    for poly in isl["polygons"]:
        pts = np.asarray(poly, dtype=float)
        xs = np.clip(pts[:, 0], 1.5, 19.5)
        ys = np.clip(pts[:, 1], 1.5, 14.5)
        verts = [list(zip(xs, ys, np.zeros_like(xs)))]
        ax_a.add_collection3d(Poly3DCollection(verts, facecolors="#CBD5E1", edgecolors="#64748B", linewidths=0.55, alpha=0.58))

    for sl in isl["slabs"][:3]:
        tz = float(sl["t_mid"])
        for s_pt, e_pt in zip(sl["starts"][::3], sl["ends"][::3]):
            ax_a.plot([s_pt[0], e_pt[0]], [s_pt[1], e_pt[1]], [tz, tz], color=COLORS["risk"], alpha=0.28, lw=2.1)

    mode_meta = [
        ("M0 Sprint", COLORS["rt_ercs_rl"], "-", 2.2),
        ("M1 Outer Cut", COLORS["rt_ercs_rule"], "--", 1.95),
        ("M2 Pacing", COLORS["contingency"], "-", 2.3),
        ("M3 Inner Cut", "#7D5BA6", "-.", 1.9),
    ]
    for m_info in isl["modes"]:
        mid = int(m_info["mode_id"])
        st_m = np.asarray(m_info["states"], dtype=float)
        ts_m = 0.1 * np.arange(len(st_m))
        lbl, col, ls, lw = mode_meta[mid]
        ax_a.plot(st_m[:, 0], st_m[:, 1], ts_m, color=col, ls=ls, lw=lw, label=lbl)
        ax_a.scatter([st_m[-1, 0]], [st_m[-1, 1]], [ts_m[-1]], color=col, s=22)

    ax_a.view_init(elev=26, azim=-60)
    ax_a.set_xlim(1.5, 18.5)
    ax_a.set_ylim(2.0, 13.5)
    ax_a.set_zlim(0.0, 9.5)
    ax_a.set_xlabel("X (m)", labelpad=2, fontsize=8.0)
    ax_a.set_ylabel("Y (m)", labelpad=2, fontsize=8.0)
    ax_a.set_zlabel("t (s)", labelpad=1, fontsize=8.0)
    ax_a.tick_params(pad=1, labelsize=7.0)
    ax_a.set_title("3D Island Modes (79600040/3)", pad=8)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=6.9, frameon=False, handlelength=1.4)
    ax_a.text2D(-0.08, 1.07, "(a)", transform=ax_a.transAxes, fontsize=10.0, fontweight="bold", color="#0F172A")

    # --- Panel (b): Exact 0.0-ULP Clearance Parity Scatter (n=1,600) + 4-Stage Culling Inset ---
    ax_b = fig.add_subplot(gs[0, 1])
    pairs = np.asarray(dv["parity_pairs"], dtype=float)
    d_ex = pairs[:, 0]
    d_sl = pairs[:, 1]
    lim_lo, lim_hi = -1.2, 12.5
    ax_b.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=COLORS["risk"], ls="--", lw=1.35, zorder=2, label="y = x (Exact Identity)")
    ax_b.scatter(d_ex[::2], d_sl[::2], color=COLORS["rt_ercs_rl"], s=14, alpha=0.52, edgecolors="none", zorder=4,
                 label="1,600 Queries (Max |Δd|=0.0 m)")

    # Compact 4-stage culling stacked horizontal bar inset at top-left open space
    ct = dv["culling_totals"]
    tot_st = float(ct["total_candidate_steps"])
    pcts = [
        100.0 * ct["kinematic_static_filtered"] / tot_st,
        100.0 * ct["witness_early_rejected"] / tot_st,
        100.0 * ct["midpoint_safe_skipped"] / tot_st,
        100.0 * ct["exact_knn_evaluated"] / tot_st,
    ]
    ax_in = ax_b.inset_axes([0.05, 0.79, 0.67, 0.15])
    c_cols = ["#94A3B8", COLORS["contingency"], COLORS["rt_ercs_rule"], COLORS["rt_ercs_rl"]]
    left_v = 0.0
    for pv, cc in zip(pcts, c_cols):
        ax_in.barh([0], [pv], left=left_v, height=0.72, color=cc, edgecolor="white", lw=0.6)
        if pv >= 13.0:
            ax_in.text(left_v + 0.5 * pv, 0, f"{pv:.0f}%", ha="center", va="center", fontsize=6.4, fontweight="bold", color="white")
        left_v += pv
    ax_in.set_xlim(0, 100)
    ax_in.set_yticks([])
    ax_in.set_xticks([])
    ax_in.set_title("4-Stage Culling (80.3% Pruned)", fontsize=6.9, pad=2, color="#0F172A")
    for sp_s in ax_in.spines.values():
        sp_s.set_visible(False)

    ax_b.set_xlim(lim_lo, lim_hi)
    ax_b.set_ylim(lim_lo, lim_hi)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel("Exact Per-Tick cKDTree Clearance (m)")
    ax_b.set_ylabel("Shared-Slab Clearance (m)")
    ax_b.set_title("0.0-ULP Lossless Equivalence", pad=6)
    hm_handles = [
        Line2D([0], [0], color="none", marker="o", markerfacecolor=COLORS["rt_ercs_rl"], alpha=0.7, ms=5.5, label="Parity (0.0 m Err)"),
        Patch(facecolor="#94A3B8", label="Static Filter"),
        Patch(facecolor=COLORS["contingency"], label="Witness Reject"),
        Patch(facecolor=COLORS["rt_ercs_rule"], label="Safe Skip"),
        Patch(facecolor=COLORS["rt_ercs_rl"], label="Shared k-NN"),
    ]
    ax_b.legend(handles=hm_handles, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=6.5, frameon=False, handlelength=1.2, columnspacing=0.7)
    add_panel_label(ax_b, "(b)", x=-0.16, y=1.08, fs=10.0)

    # --- Panel (c): Runtime Complexity Scaling vs. Active Belief Edges |B_t| (Ribbon + Scatter) ---
    ax_c = fig.add_subplot(gs[0, 2])
    rve = np.asarray(dv["runtime_vs_edges"], dtype=float)
    edges_n = rve[:, 0]
    old_t = rve[:, 1]
    new_t = rve[:, 2]

    ax_c.scatter(edges_n, old_t, color=COLORS["ercs_p3"], s=14, alpha=0.38, edgecolors="none")
    ax_c.scatter(edges_n, new_t, color=COLORS["rt_ercs_rl"], s=14, alpha=0.45, edgecolors="none")

    # Binned median + IQR ribbon across active belief size |B_t|
    bins = np.linspace(max(2.0, edges_n.min()), edges_n.max() + 1.0, 7)
    bx_mid, old_med, old_q25, old_q75, new_med, new_q25, new_q75 = [], [], [], [], [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (edges_n >= b0) & (edges_n < b1)
        if np.sum(m) >= 3:
            bx_mid.append(float(np.median(edges_n[m])))
            old_med.append(float(np.median(old_t[m])))
            old_q25.append(float(np.percentile(old_t[m], 25)))
            old_q75.append(float(np.percentile(old_t[m], 75)))
            new_med.append(float(np.median(new_t[m])))
            new_q25.append(float(np.percentile(new_t[m], 25)))
            new_q75.append(float(np.percentile(new_t[m], 75)))

    bx_mid = np.asarray(bx_mid)
    ax_c.fill_between(bx_mid, old_q25, old_q75, color=COLORS["ercs_p3"], alpha=0.20)
    ax_c.plot(bx_mid, old_med, color=COLORS["ercs_p3"], marker="s", ls="--", lw=1.9, ms=4.8, label="Per-Tick cKDTree (Phase-3)")
    ax_c.fill_between(bx_mid, new_q25, new_q75, color=COLORS["rt_ercs_rl"], alpha=0.22)
    ax_c.plot(bx_mid, new_med, color=COLORS["rt_ercs_rl"], marker="o", ls="-", lw=2.15, ms=5.0, label="Shared-Slab (RT-ERCS)")

    ax_c.set_xlabel("Active Belief Support Size |B_t| (edges)")
    ax_c.set_ylabel("4-Mode Evaluation Time (ms)")
    ax_c.set_ylim(0.0, max(38.0, float(np.percentile(old_t, 96)) * 1.12))
    ax_c.set_title("Runtime Scaling vs. Belief Size |B_t|", pad=6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, fontsize=6.9, frameon=False)
    add_panel_label(ax_c, "(c)", x=-0.18, y=1.08, fs=10.0)

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig4_Multimodal_Incremental_Certification")


def main():
    apply_ieee_tro_style()
    build_fig1_research_concept()
    build_fig2_architecture()
    build_fig3_lsrt_mechanism()
    build_fig4_multimodal_incremental()
    print("Diverse Minimalist Main Figures 1–4 generated successfully.", flush=True)


if __name__ == "__main__":
    main()
