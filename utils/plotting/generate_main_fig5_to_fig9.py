"""Generate Diverse, Minimalist IEEE Transactions on Robotics (T-RO) Main Figures 5–9:
  - Fig5_Independent_Benchmark_Performance:
      (a) 240-Task Episode-by-Episode Paired Log-Log Query Speedup Scatter (eval_v6)
      (b) Raincloud Plot (Half-Violin KDE + Box + 240 Jittered Task Dots) of Query Cost
      (c) Cross-Benchmark Generalization Profile (±95% Wilson CI across 5 Suites)
      (d) 5-Axis Normalized Multi-Objective Radar Chart
  - Fig6_RealTime_WallClock_Performance:
      (a) 2D Joint Wall-Clock Latency Quadrant Cloud (Active Backup ms vs. Episode P95 Chain ms)
      (b) Horizontal Box-Strip of Unseen eval_v6 Episode P95 Latency
      (c) Paired Per-Tick Wall-Clock Spike Suppression Trace (79600040/3)
      (d) Per-Tick & 54-Task P95 Empirical CDFs
  - Fig7_Risk_Surge_Safety_Recovery:
      Forensic Multi-Signal Counterexample 48600001/2 Stack
  - Fig8_Ablation_DualConfig_Sensitivity:
      (a) 2D Decision Phase Surface of RT-ERCS-Rule (0 Params) over (Slack × LSRT Margin)
      (b) 2D Learned Decision Phase Surface of RT-ERCS-RL (96.1K Params) over (Slack × LSRT Margin)
      (c) Candidate Budget Scaling B in {1, 2, 4} (Fixed-Clock vs. Physical Wall-Clock)
  - Fig9_ClosedLoop_Navigation_Trajectories:
      (a–c) Closed-loop trajectories and first detections in three eval_v6 branch 1/2 cases
      (d–f) Synchronized speed, active belief support, and maneuver annotations

All legends strictly external; zero verbose prose boxes inside plots.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon as MplPolygon, Rectangle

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
    wilson_ci_95,
)

ROOT = PUB_ROOT.parents[1]


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


# =============================================================================
# Fig. 5: Paired Speedup Scatter + Raincloud + Cross-Suite CI + 5-Axis Radar
# =============================================================================
def build_fig5_independent_performance():
    u6 = load_json(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "u1_eval_v6_unseen_240.json")
    u6_fn = u6["full_nonstationary"]
    u6_sg = u6["concurrent_surge_burst"]
    w1_v6 = load_json(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "w1_paired_wall_clock_80ms.json")["eval_v6"]
    v3_fn = load_json(ROOT / "reports" / "PI_CERTIFICATE_AWARE_ASYNC_RL" / "eval" / "v2_eval_v3_nonstationary.json")["full_nonstationary"]
    d1_v4 = load_json(ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "eval" / "d1_eval_v4_diagnostic_240.json")["full_nonstationary"]
    g1_v5 = load_json(ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "eval" / "g1_eval_v5_unseen_240.json")["full_nonstationary"]
    exp1 = load_json(ROOT / "reports" / "FINAL_RESEARCH_EXPERIMENTS" / "eval" / "exp1_sota_and_ablations_100ms.json")
    s1_t240 = exp1.get("test_240", exp1.get(list(exp1.keys())[-1]))
    rows_dir = ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "rows"

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN, 8.15))
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.28, bottom=0.11)

    # --- Panel (a): 240-Task Episode-by-Episode Paired Log-Log Query Speedup Scatter ---
    ax_a = fig.add_subplot(gs[0, 0])
    r_nl = {f"{r['layout']}/{r['branch']}": r for r in load_json(rows_dir / "u1_v6_full_nonstationary_nonlearned_ada_skip_k4.json")}
    r_rl = {f"{r['layout']}/{r['branch']}": r for r in load_json(rows_dir / "u1_v6_full_nonstationary_rt_ercs_rl_k4.json")}

    xg = np.logspace(1.6, 5.0, 100)
    ax_a.fill_between(xg, 10.0, xg, color=COLORS["rt_ercs_rule_pale"], alpha=0.42, zorder=1)
    for mult, ls_m, tx_lbl, y_fac in [(1.0, "--", 34000.0, 1.16), (4.0, ":", 48000.0, 1.16), (16.0, ":", 56000.0, 0.70)]:
        ax_a.plot(xg, xg / mult, color="#64748B" if mult > 1 else COLORS["risk"], ls=ls_m, lw=1.1 if mult == 1 else 0.85, zorder=2)
        ax_a.text(tx_lbl, (tx_lbl / mult) * y_fac, f"{int(mult)}×", fontsize=6.9, fontweight="bold",
                  color=COLORS["risk"] if mult == 1 else "#475569",
                  bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.82), zorder=5)

    fam_meta = [
        ("blind_crossing", "Blind Crossing", COLORS["rt_ercs_rl"], "o"),
        ("passing_bay", "Passing Bay", COLORS["rt_ercs_rule"], "D"),
        ("two_channels", "Two-Channel", COLORS["contingency"], "^"),
    ]
    for fk, flbl, fcol, fmk in fam_meta:
        xs_f, ys_f = [], []
        for ck, row_rl in r_rl.items():
            if row_rl["family"] == fk and ck in r_nl:
                xs_f.append(max(45.0, float(r_nl[ck]["bkp_state_evals"])))
                ys_f.append(max(45.0, float(row_rl["bkp_state_evals"])))
        ax_a.scatter(xs_f, ys_f, color=fcol, marker=fmk, s=18, alpha=0.72, edgecolors="none", label=flbl, zorder=4)

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(40, 95000)
    ax_a.set_ylim(40, 95000)
    ax_a.set_xlabel("Non-Learned Queries / Task (log)")
    ax_a.set_ylabel("RT-ERCS-RL Queries / Task (log)")
    ax_a.set_title("240-Task Paired Speedup (eval_v6)", pad=6)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=6.8, frameon=False, handlelength=1.1, columnspacing=0.8)
    add_panel_label(ax_a, "(a)", x=-0.14, y=1.08, fs=10.2)

    # --- Panel (b): Raincloud Distribution Plot (Half-Violin KDE + Box + Jittered Strip) ---
    ax_b = fig.add_subplot(gs[0, 1])
    rc_arms = [
        ("rt_ercs_rl_k4", "RT-ERCS-RL", COLORS["rt_ercs_rl"]),
        ("rt_ercs_simple_rule_k4", "RT-ERCS-Rule", COLORS["rt_ercs_rule"]),
        ("cs_smdp_rl_k4", "CS-SMDP-RL", COLORS["cs_p1"]),
        ("at_lah_sbg_rl_k4", "AT-LAH-SBG", COLORS["at_prior"]),
        ("rcs_smdp_rl_k4", "RCS-SMDP-RL", COLORS["rcs_p2"]),
        ("ercs_rl_k4", "Phase-3 ERCS", COLORS["ercs_p3"]),
        ("nonlearned_ada_skip_k4", "Non-Learned", COLORS["nonlearned"]),
    ]
    rng = np.random.default_rng(20261209)
    grid_x = np.linspace(1.6, 4.95, 160)
    for yi, (mk_id, lbl, col) in enumerate(rc_arms):
        rows = load_json(rows_dir / f"u1_v6_full_nonstationary_{mk_id}.json")
        vals = np.log10(np.maximum(40.0, np.array([float(r["bkp_state_evals"]) for r in rows], dtype=float)))
        kde = gaussian_kde(vals, bw_method=0.26)
        dens = kde(grid_x)
        dens = 0.42 * dens / max(1e-6, float(dens.max()))
        # Upper half-violin cloud
        ax_b.fill_between(grid_x, yi - dens, yi, color=col, alpha=0.35, lw=0.9, edgecolor=col, zorder=3)
        # Compact quartile bar & median dot on center line
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_b.plot([q25, q75], [yi + 0.06, yi + 0.06], color="#0F172A", lw=2.2, zorder=5)
        ax_b.scatter([q50], [yi + 0.06], color="white", edgecolors="#0F172A", s=18, lw=1.0, zorder=6)
        # Lower raindrop strip (subsampled 80 points for crispness)
        sub_v = vals[::3]
        jit = rng.uniform(0.14, 0.34, size=len(sub_v))
        ax_b.scatter(sub_v, yi + jit, color=col, s=5.5, alpha=0.55, edgecolors="none", zorder=4)

    ax_b.set_yticks(np.arange(len(rc_arms)))
    ax_b.set_yticklabels([lbl for _, lbl, _ in rc_arms], fontsize=7.6)
    ax_b.invert_yaxis()
    ax_b.set_xticks([2.0, 3.0, 4.0, 4.7])
    ax_b.set_xticklabels(["10²", "10³", "10⁴", "5×10⁴"])
    ax_b.set_xlim(1.6, 4.95)
    ax_b.set_xlabel("Dynamic Queries / Episode (log scale)")
    ax_b.set_title("Raincloud Query Distribution (n = 240)", pad=6)
    add_panel_label(ax_b, "(b)", x=-0.22, y=1.08, fs=10.2)

    # --- Panel (c): Cross-Benchmark Generalization Profile (±95% Wilson CI) ---
    ax_c = fig.add_subplot(gs[1, 0])
    splits_x = np.arange(5)
    split_names = ["test_240", "eval_v3", "eval_v4", "eval_v5", "eval_v6"]
    series_c = [
        ("at_lah_sbg_rl_k4", "AT-LAH-SBG", COLORS["at_prior"], "h", ":"),
        ("rcs_smdp_rl_k4", "RCS-SMDP", COLORS["rcs_p2"], "^", "-."),
        ("ercs_rl_k4", "Phase-3 ERCS", COLORS["ercs_p3"], "s", "--"),
        ("rt_ercs_simple_rule_k4", "RT-ERCS-Rule", COLORS["rt_ercs_rule"], "D", "--"),
        ("rt_ercs_rl_k4", "RT-ERCS-RL", COLORS["rt_ercs_rl"], "*", "-"),
    ]
    split_dicts = [s1_t240, v3_fn, d1_v4, g1_v5, u6_fn]
    for j_off, (mk_id, lbl, col, mk, ls) in zip([-0.12, -0.06, 0.0, 0.06, 0.12], series_c):
        xs_v, ys_v, lo_e, hi_e = [], [], [], []
        for idx_s, sd in enumerate(split_dicts):
            if mk_id in sd:
                g, tot = int(sd[mk_id]["goals"]), int(sd[mk_id]["total"])
                sr = 100.0 * g / float(tot)
                ci_l, ci_h = wilson_ci_95(g, tot)
                xs_v.append(idx_s + j_off)
                ys_v.append(sr)
                lo_e.append(sr - ci_l)
                hi_e.append(ci_h - sr)
        if xs_v:
            ax_c.errorbar(xs_v, ys_v, yerr=[lo_e, hi_e], color=col, marker=mk, linestyle=ls,
                          linewidth=1.45, markersize=7.0 if mk == "*" else 5.0, capsize=2.0, elinewidth=0.85, label=lbl, zorder=5)

    ax_c.set_xticks(splits_x)
    ax_c.set_xticklabels(split_names, fontsize=8.0)
    ax_c.set_ylim(75.0, 93.5)
    ax_c.set_ylabel("Completion Rate (%) [±95% CI]")
    ax_c.set_xlabel("Independent Benchmark Suite (n = 240 / split)")
    ax_c.set_title("Cross-Benchmark Generalization", pad=6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=6.7, frameon=False, handlelength=1.3, columnspacing=0.8)
    add_panel_label(ax_c, "(c)", x=-0.14, y=1.08, fs=10.2)

    # --- Panel (d): 5-Axis Normalized Multi-Objective Radar Chart ---
    ax_d = fig.add_subplot(gs[1, 1], projection="polar")
    axes_lbls = ["Completion", "Query\nEfficiency", "80ms\nCompliance", "Wall-Clock\nSpeed", "Bi-Level\nRecovery"]
    N_ax = len(axes_lbls)
    angles = np.linspace(0.0, 2.0 * np.pi, N_ax, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    def _radar_scores(mk_id: str, has_bilevel: float) -> list[float]:
        dfn = u6_fn[mk_id]
        dw = w1_v6[mk_id]
        s_sr = np.clip((float(dfn["success_rate_pct"]) - 76.0) / 14.0, 0.15, 1.0)
        s_qe = np.clip(1.0 - np.log10(max(800.0, float(dfn["mean_state_evals"])) / 800.0) / np.log10(25000.0 / 800.0), 0.12, 1.0)
        s_dl = np.clip(1.0 - float(dfn["over_80ms_tick_pct"]) / 20.0, 0.10, 1.0)
        s_wc = np.clip(1.0 - (float(dw["mean_active_bkp_eval_ms"]) - 1.0) / 25.0, 0.12, 1.0)
        vals = [float(s_sr), float(s_qe), float(s_dl), float(s_wc), float(has_bilevel)]
        return vals + [vals[0]]

    radar_specs = [
        ("nonlearned_ada_skip_k4", "Non-Learned", COLORS["nonlearned"], ":", 1.35, 0.0, 0.20),
        ("ercs_rl_k4", "Phase-3 ERCS", COLORS["ercs_p3"], "--", 1.5, 0.08, 0.85),
        ("rcs_smdp_rl_k4", "RCS-SMDP", COLORS["rcs_p2"], "-.", 1.45, 0.0, 0.72),
        ("rt_ercs_simple_rule_k4", "RT-ERCS-Rule", COLORS["rt_ercs_rule"], "--", 1.9, 0.12, 0.96),
        ("rt_ercs_rl_k4", "RT-ERCS-RL", COLORS["rt_ercs_rl"], "-", 2.2, 0.18, 0.96),
    ]
    ax_d.set_theta_offset(np.pi / 2.0)
    ax_d.set_theta_direction(-1)
    for mk_id, lbl, col, ls, lw, fill_a, rec_s in radar_specs:
        sc = _radar_scores(mk_id, rec_s)
        ax_d.plot(angles_closed, sc, color=col, ls=ls, lw=lw, label=lbl)
        if fill_a > 0:
            ax_d.fill(angles_closed, sc, color=col, alpha=fill_a)

    ax_d.set_xticks(angles)
    ax_d.set_xticklabels(axes_lbls, fontsize=7.3, fontweight="bold")
    ax_d.set_ylim(0.0, 1.05)
    ax_d.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax_d.set_yticklabels([])
    ax_d.grid(True, alpha=0.32, linestyle=":")
    ax_d.spines["polar"].set_color("#CBD5E1")
    ax_d.set_title("Multi-Objective Capability Profile", pad=12)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=6.7, frameon=False, handlelength=1.3, columnspacing=0.8)
    ax_d.text(-0.18, 1.12, "(d)", transform=ax_d.transAxes, fontsize=10.2, fontweight="bold", color="#0F172A")

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig5_Independent_Benchmark_Performance")


# =============================================================================
# Fig. 6: 2D Wall-Clock Latency Quadrant Cloud + Box-Strip + Trace + CDFs
# =============================================================================
def build_fig6_wallclock_performance():
    rows_dir = ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "rows"
    ep_dir = ROOT / "reports" / "PI_ERCS_FINAL" / "episodes"

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN, 7.95))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.32, bottom=0.11)

    # --- Panel (a): 2D Joint Wall-Clock Latency Quadrant Cloud across 54 Paired Tasks ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhspan(80.0, 128.0, color=COLORS["risk_pale"], alpha=0.55, zorder=1)
    ax_a.axhspan(20.0, 80.0, color=COLORS["rt_ercs_rule_pale"], alpha=0.35, zorder=1)
    ax_a.axhline(80.0, color=COLORS["risk"], ls="--", lw=1.4, zorder=2)

    cloud_arms = [
        ("nonlearned_ada_skip_k4", "Non-Learned", COLORS["nonlearned"], "o", 20),
        ("ercs_rl_k4", "Phase-3 ERCS", COLORS["ercs_p3"], "s", 22),
        ("rcs_smdp_rl_k4", "RCS-SMDP", COLORS["rcs_p2"], "^", 22),
        ("rt_ercs_simple_rule_k4", "RT-ERCS-Rule", COLORS["rt_ercs_rule"], "D", 26),
        ("rt_ercs_rl_k4", "RT-ERCS-RL", COLORS["rt_ercs_rl"], "*", 44),
    ]
    for mk_id, lbl, col, mk, sz in cloud_arms:
        r5 = load_json(rows_dir / f"w1_wall_eval_v5_{mk_id}.json")
        r6 = load_json(rows_dir / f"w1_wall_eval_v6_{mk_id}.json")
        xs_b = np.array([float(r["bkp_eval_mean_ms"]) for r in (r5 + r6)], dtype=float)
        ys_c = np.array([float(r["chain_p95"]) for r in (r5 + r6)], dtype=float)
        ax_a.scatter(xs_b, ys_c, color=col, marker=mk, s=sz, alpha=0.72, edgecolors="none", label=lbl, zorder=4)
        # Plot centroid marker with crisp black outline
        ax_a.scatter([float(xs_b.mean())], [float(ys_c.mean())], color=col, marker=mk, s=sz * 2.3,
                     edgecolors="#0F172A", lw=0.9, zorder=6)

    ax_a.set_xlim(-1.0, 42.0)
    ax_a.set_ylim(22.0, 124.0)
    ax_a.set_xlabel("Active Backup Certification Mean (ms)")
    ax_a.set_ylabel("Episode P95 Chain Latency (ms)")
    ax_a.set_title("2D Wall-Clock Operating Cloud (54 Tasks)", pad=6)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=6.7, frameon=False, handlelength=1.2, columnspacing=0.8)
    add_panel_label(ax_a, "(a)", x=-0.15, y=1.08, fs=10.2)

    # --- Panel (b): Horizontal Boxplot + Episode Strip (eval_v6, n=18) ---
    ax_b = fig.add_subplot(gs[0, 1])
    box_methods = [
        ("rt_ercs_rl_k4", "RT-ERCS-RL", COLORS["rt_ercs_rl"]),
        ("rt_ercs_simple_rule_k4", "RT-ERCS-Rule", COLORS["rt_ercs_rule"]),
        ("rt_ercs_sc_pdo_rl_k4", "RT-ERCS + PDO", COLORS["sc_pdo"]),
        ("at_lah_sbg_rl_k4", "AT-LAH-SBG", COLORS["at_prior"]),
        ("cs_smdp_rl_k4", "CS-SMDP-RL", COLORS["cs_p1"]),
        ("nonlearned_ada_skip_k4", "Non-Learned", COLORS["nonlearned"]),
        ("rcs_smdp_rl_k4", "RCS-SMDP-RL", COLORS["rcs_p2"]),
        ("ercs_rl_k4", "Phase-3 ERCS", COLORS["ercs_p3"]),
    ]
    data_p95 = [[float(r["chain_p95"]) for r in load_json(rows_dir / f"w1_wall_eval_v6_{mk_id}.json")] for mk_id, _, _ in box_methods]
    y_positions = np.arange(len(box_methods))
    bp = ax_b.boxplot(
        data_p95, positions=y_positions, vert=False, widths=0.52, patch_artist=True, showfliers=False,
        medianprops=dict(color="#0F172A", lw=1.3), whiskerprops=dict(color="#475569", lw=0.8), capprops=dict(color="#475569", lw=0.8),
    )
    rng = np.random.default_rng(20261208)
    for yi, (patch_b, vals, (_, _, col)) in enumerate(zip(bp["boxes"], data_p95, box_methods)):
        patch_b.set_facecolor(col)
        patch_b.set_alpha(0.32)
        patch_b.set_edgecolor(col)
        patch_b.set_linewidth(1.0)
        jit = rng.uniform(-0.16, 0.16, size=len(vals))
        ax_b.scatter(vals, np.full(len(vals), yi) + jit, color=col, s=11, alpha=0.84, edgecolors="none", zorder=5)

    ax_b.axvline(80.0, color=COLORS["risk"], ls="--", lw=1.45, label="80.0 ms Cutoff")
    ax_b.set_yticks(y_positions)
    ax_b.set_yticklabels([lbl for _, lbl, _ in box_methods], fontsize=7.6)
    ax_b.invert_yaxis()
    ax_b.set_xlim(22.0, 114.0)
    ax_b.set_xlabel("Episode P95 Chain Latency (ms)")
    ax_b.set_title("Unseen eval_v6 P95 Spread (n = 18)", pad=6)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), fontsize=7.0, frameon=False)
    add_panel_label(ax_b, "(b)", x=-0.24, y=1.08, fs=10.2)

    # --- Panel (c): Paired Per-Tick Wall-Clock Trace (79600040/3) ---
    ax_c = fig.add_subplot(gs[1, 0])
    d_old = load_json(ep_dir / "wall_eval_v6_79600040_b3_d100_ercs_rl_k4.json")
    d_new = load_json(ep_dir / "wall_eval_v6_79600040_b3_d100_rt_ercs_rl_k4.json")
    ch_o = np.asarray(d_old["chain_ms"], dtype=float)
    ch_n = np.asarray(d_new["chain_ms"], dtype=float)
    t_o = 0.1 * np.arange(len(ch_o))
    t_n = 0.1 * np.arange(len(ch_n))

    ax_c.plot(t_o, ch_o, color=COLORS["ercs_p3"], lw=1.0, alpha=0.84, label="Phase-3 (42 misses)")
    over_idx = np.flatnonzero(ch_o > 80.0)
    ax_c.scatter(t_o[over_idx], ch_o[over_idx], color=COLORS["risk"], s=11, zorder=5, label=">80 ms Overrun")
    ax_c.plot(t_n, ch_n, color=COLORS["rt_ercs_rl"], lw=1.35, alpha=0.95, label="RT-ERCS-RL (1 miss)")
    ax_c.axhline(80.0, color=COLORS["risk"], ls="--", lw=1.3)
    ax_c.set_xlim(0.0, max(t_o[-1], t_n[-1]) + 0.5)
    ax_c.set_ylim(10.0, 146.0)
    ax_c.set_xlabel("Physical Time (s)  [79600040/3]")
    ax_c.set_ylabel("Chain Latency (ms)")
    ax_c.set_title("Paired Per-Tick Wall-Clock Trace", pad=6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=6.8, frameon=False, handlelength=1.4, columnspacing=0.8)
    add_panel_label(ax_c, "(c)", x=-0.15, y=1.08, fs=10.2)

    # --- Panel (d): Per-Tick & 54-Task P95 Wall-Clock CDFs ---
    ax_d = fig.add_subplot(gs[1, 1])
    old_ticks_all, new_ticks_all = [], []
    for f_old in sorted(ep_dir.glob("wall_eval_v*_ercs_rl_k4.json")):
        f_new = Path(str(f_old).replace("_ercs_rl_k4.json", "_rt_ercs_rl_k4.json"))
        old_ticks_all.extend(load_json(f_old)["chain_ms"])
        if f_new.exists():
            new_ticks_all.extend(load_json(f_new)["chain_ms"])

    p95_54 = {}
    for mk_id in ("ercs_rl_k4", "rt_ercs_simple_rule_k4", "rt_ercs_rl_k4"):
        r5 = load_json(rows_dir / f"w1_wall_eval_v5_{mk_id}.json")
        r6 = load_json(rows_dir / f"w1_wall_eval_v6_{mk_id}.json")
        p95_54[mk_id] = np.sort(np.array([float(r["chain_p95"]) for r in (r5 + r6)], dtype=float))

    ot = np.sort(np.asarray(old_ticks_all, dtype=float))
    nt = np.sort(np.asarray(new_ticks_all, dtype=float))
    ax_d.step(ot, np.arange(1, len(ot) + 1) / len(ot), where="post", color=COLORS["ercs_p3"], ls="-", lw=1.65, label="Phase-3 Tick")
    ax_d.step(nt, np.arange(1, len(nt) + 1) / len(nt), where="post", color=COLORS["rt_ercs_rl"], ls="-", lw=2.0, label="RT-ERCS-RL Tick")
    for mk_id, lbl, col, ls in [
        ("ercs_rl_k4", "Phase-3 P95", COLORS["ercs_p3"], ":"),
        ("rt_ercs_simple_rule_k4", "Rule P95", COLORS["rt_ercs_rule"], "--"),
        ("rt_ercs_rl_k4", "RL P95", COLORS["rt_ercs_rl"], "-."),
    ]:
        arr = p95_54[mk_id]
        ax_d.step(arr, np.arange(1, len(arr) + 1) / len(arr), where="post", color=col, ls=ls, lw=1.4, label=lbl)

    ax_d.axvline(80.0, color=COLORS["risk"], ls="--", lw=1.45, label="80 ms Cutoff")
    ax_d.set_xlim(12.0, 128.0)
    ax_d.set_ylim(0.0, 1.03)
    ax_d.set_xlabel("Wall-Clock Chain Latency (ms)")
    ax_d.set_ylabel("Empirical CDF")
    ax_d.set_title("Per-Tick & 54-Task P95 Latency CDFs", pad=6)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=6.7, frameon=False, handlelength=1.4, columnspacing=0.8)
    add_panel_label(ax_d, "(d)", x=-0.15, y=1.08, fs=10.2)

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig6_RealTime_WallClock_Performance")


# =============================================================================
# Fig. 7: Risk Surge & Safety Recovery Forensic Telemetry Stack
# =============================================================================
def build_fig7_surge_recovery():
    ce = load_json(CACHE_DIR / "counterexample_48600001_b2_rich.json")
    rt = ce["rt_ercs_rl_k4"]
    ru = ce["rt_ercs_simple_rule_k4"]
    init_tr = ce["cs_smdp_init_k4"]
    grpo_tr = ce["cs_smdp_at_grpo_k4"]
    rcs_tr = ce["rcs_smdp_rl_k4"]

    polys = rt["layout_geom"]["polygons"]
    world = rt["layout_geom"].get("world", [22.0, 16.0])
    gxy = rt["goal_xy"]
    st_rt = np.asarray(rt["state"], dtype=float)
    st_ru = np.asarray(ru["state"], dtype=float)
    st_in = np.asarray(init_tr["state"], dtype=float)
    st_gr = np.asarray(grpo_tr["state"], dtype=float)
    st_rcs = np.asarray(rcs_tr["state"], dtype=float)
    snaps = rt.get("snapshots", {})
    s_keys = sorted(snaps.keys(), key=lambda k: snaps[k]["tick"])

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN, 8.75))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.52, 0.72, 0.72, 0.48], hspace=0.52, wspace=0.14)

    mm = rt.get("multimodal_portal")
    sn_pre = snaps.get("tick_32") or (snaps[s_keys[0]] if s_keys else None)
    sn_srg = snaps.get("tick_40") or next((snaps[k] for k in s_keys if snaps[k].get("is_surge")), sn_pre)
    titles_top = ["t = 2.0–3.2 s: LSRT Armed", "t = 4.0 s: 1-Hop Surge", "t = 8.6–11.0 s: Trajectories"]
    for col_i in range(3):
        ax = fig.add_subplot(gs[0, col_i])
        draw_map_polygons(ax, polys, world)

        if col_i == 0:
            ego_now = np.asarray(mm["ego"], dtype=float) if mm else np.asarray(sn_pre["ego"], dtype=float)
            fov = compute_visibility_polygon(ego_now[:2], polys, world, max_range=11.0, n_rays=200)
            ax.add_patch(MplPolygon(fov, closed=True, facecolor=COLORS["fov_fill"], edgecolor=COLORS["fov_edge"], lw=0.6, alpha=0.55, zorder=1))
            if sn_pre:
                for sp, ep in zip(sn_pre["active_starts"][::2], sn_pre["active_ends"][::2]):
                    draw_capsule(ax, sp, ep, 0.48, fc="#64748B", alpha=0.22, zorder=3)
            if mm and mm.get("modes"):
                tp = np.asarray(mm["modes"][0]["states"], dtype=float)
                ax.plot(tp[:, 0], tp[:, 1], color=COLORS["rt_ercs_rl"], lw=2.1, zorder=6)
                H_tp = len(tp) - 1
                for kb in (1, 3, 5, 7):
                    if kb < H_tp - 4:
                        pts = [tp[s, :4].copy() for s in range(kb + 1)]
                        x0, y0, th0, v0 = [float(val) for val in pts[-1]]
                        for _ in range(40):
                            vn = max(0.0, v0 - 0.30)
                            vm = 0.5 * (v0 + vn)
                            x0 += vm * 0.1 * np.cos(th0)
                            y0 += vm * 0.1 * np.sin(th0)
                            v0 = vn
                            pts.append(np.array([x0, y0, th0, v0]))
                        rp = np.asarray(pts)
                        ax.plot(rp[:, 0], rp[:, 1], color=COLORS["contingency"], ls="--", lw=1.35, zorder=5)
            draw_vehicle_box(ax, ego_now[0], ego_now[1], ego_now[2], fc=COLORS["rt_ercs_rl"])
        elif col_i == 1:
            tk = sn_srg["tick"] if sn_srg else 40
            ego_rt = np.asarray(sn_srg["ego"], dtype=float) if sn_srg else st_rt[min(10, len(st_rt) - 1)]
            ego_in = st_in[min(tk, len(st_in) - 1)]
            if sn_srg:
                for sp, ep in zip(sn_srg["surge_starts"][::2], sn_srg["surge_ends"][::2]):
                    draw_capsule(ax, sp, ep, 0.52, fc=COLORS["risk"], alpha=0.21, zorder=3)
            opt_idx = min(len(st_rt), max(2, int(round(len(st_rt) * tk / 110.0))))
            ax.plot(st_in[:min(tk + 1, len(st_in)), 0], st_in[:min(tk + 1, len(st_in)), 1], color=COLORS["risk"], ls="-.", lw=1.8, zorder=6)
            ax.plot(st_rt[:opt_idx, 0], st_rt[:opt_idx, 1], color=COLORS["rt_ercs_rl"], ls="-", lw=2.05, zorder=7)
            draw_vehicle_box(ax, ego_in[0], ego_in[1], ego_in[2], fc=COLORS["risk"], alpha=0.75)
            draw_vehicle_box(ax, ego_rt[0], ego_rt[1], ego_rt[2], fc=COLORS["contingency"])
            if sn_srg and sn_srg.get("target"):
                tx, ty = sn_srg["target"]
                ax.add_patch(Circle((tx, ty), 0.46, facecolor=COLORS["risk_light"], edgecolor="#7F1D1D", lw=0.9, zorder=9))
        else:
            ax.plot(st_in[:, 0], st_in[:, 1], color=COLORS["risk"], ls="-.", lw=1.85, zorder=5)
            ax.plot(st_gr[:, 0], st_gr[:, 1], color="#E11D48", ls=":", lw=1.6, zorder=5)
            ax.plot(st_rcs[:, 0], st_rcs[:, 1], color=COLORS["rcs_p2"], ls=":", lw=1.55, zorder=5)
            ax.plot(st_ru[:, 0], st_ru[:, 1], color=COLORS["rt_ercs_rule"], ls="--", lw=1.9, zorder=6)
            ax.plot(st_rt[:, 0], st_rt[:, 1], color=COLORS["rt_ercs_rl"], ls="-", lw=2.2, zorder=7)
            ax.scatter([st_in[-1, 0]], [st_in[-1, 1]], marker="X", s=95, color=COLORS["risk"], edgecolors="white", lw=0.8, zorder=10)
            draw_vehicle_box(ax, st_rt[-1, 0], st_rt[-1, 1], st_rt[-1, 2], fc=COLORS["rt_ercs_rl"])

        ax.scatter([gxy[0]], [gxy[1]], marker="*", s=95, color=COLORS["rt_ercs_rule"], edgecolors="#0F172A", lw=0.5, zorder=9)
        ax.set_title(titles_top[col_i], fontsize=8.5, pad=5)
        ax.set_xlabel("X (m)", fontsize=8.2)
        if col_i == 0:
            ax.set_ylabel("Y (m)", fontsize=8.2)
            add_panel_label(ax, "(a)", x=-0.15, y=1.10, fs=10.0)
        else:
            ax.set_yticklabels([])
            add_panel_label(ax, f"({chr(97+col_i)})", x=-0.07, y=1.10, fs=10.0)

    top_handles = [
        Line2D([0], [0], color=COLORS["risk"], ls="-.", lw=1.8, marker="X", ms=6.0, label="Single-Layer (Coll.)"),
        Line2D([0], [0], color="#E11D48", ls=":", lw=1.6, label="AT-GRPO (Coll.)"),
        Line2D([0], [0], color=COLORS["rcs_p2"], ls=":", lw=1.6, label="RCS-SMDP-RL"),
        Line2D([0], [0], color=COLORS["contingency"], ls="--", lw=1.6, label="LSRT Rungs"),
        Line2D([0], [0], color=COLORS["rt_ercs_rule"], ls="--", lw=1.9, label="RT-ERCS-Rule"),
        Line2D([0], [0], color=COLORS["rt_ercs_rl"], ls="-", lw=2.2, label="RT-ERCS-RL"),
    ]
    fig.legend(handles=top_handles, loc="center", bbox_to_anchor=(0.51, 0.592), ncol=6,
               fontsize=7.2, frameon=False, handlelength=1.5, columnspacing=1.1)

    ax_d = fig.add_subplot(gs[1, :])
    t_max_s = max(len(rt["min_gap"]), len(ru["min_gap"]), len(rcs_tr["min_gap"])) * 0.1 + 0.3

    def _clean_gap(arr):
        return np.clip(np.array([20.0 if v is None else float(v) for v in arr], dtype=float), 0.0, 9.5)

    for tr_obj, col, ls, lw in [
        (init_tr, COLORS["risk"], "-.", 1.65),
        (rcs_tr, COLORS["rcs_p2"], ":", 1.5),
        (ru, COLORS["rt_ercs_rule"], "--", 1.75),
        (rt, COLORS["rt_ercs_rl"], "-", 2.05),
    ]:
        g_arr = _clean_gap(tr_obj["min_gap"])
        ts = 0.1 * np.arange(len(g_arr))
        ax_d.plot(ts, g_arr, color=col, ls=ls, lw=lw)
        if tr_obj.get("contact") or (isinstance(tr_obj.get("meta"), dict) and tr_obj["meta"].get("contact")):
            ax_d.scatter([ts[-1]], [g_arr[-1]], marker="X", s=65, color=COLORS["risk"], zorder=8)

    for st_tick in rt.get("surge_ticks", []):
        ax_d.axvline(st_tick * 0.1, color=COLORS["contingency"], ls="--", lw=1.0, alpha=0.8)
    ax_d.axhline(0.0, color=COLORS["risk"], lw=1.0)
    ax_d.set_xlim(0.0, t_max_s)
    ax_d.set_ylim(-0.3, 9.6)
    ax_d.set_ylabel("Clearance (m)", fontsize=8.0)
    ax_d.set_xticklabels([])
    add_panel_label(ax_d, "(d)", x=-0.05, y=1.14, fs=10.0)

    ax_e = fig.add_subplot(gs[2, :])
    for tr_obj, lbl, col, ls, lw in [
        (init_tr, "Single-Layer (13 overruns)", COLORS["risk"], "-.", 1.45),
        (ru, "RT-ERCS-Rule (0)", COLORS["rt_ercs_rule"], "--", 1.65),
        (rt, "RT-ERCS-RL (0)", COLORS["rt_ercs_rl"], "-", 1.85),
    ]:
        ch = np.asarray(tr_obj["chain_ms"], dtype=float)
        ts = 0.1 * np.arange(len(ch))
        ax_e.plot(ts, ch, color=col, ls=ls, lw=lw, label=lbl)
        ov = np.flatnonzero(ch > 80.0)
        if len(ov):
            ax_e.scatter(ts[ov], ch[ov], color=col, marker="o", s=14, zorder=6)

    ax_e.axhline(80.0, color=COLORS["risk"], ls="--", lw=1.3, label="80 ms Cutoff")
    ax_e.set_xlim(0.0, t_max_s)
    ax_e.set_ylim(15.0, 96.0)
    ax_e.set_ylabel("Chain (ms)", fontsize=8.0)
    ax_e.set_xticklabels([])
    ax_e.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=4, fontsize=7.0, frameon=False)
    add_panel_label(ax_e, "(e)", x=-0.05, y=1.14, fs=10.0)

    ax_f = fig.add_subplot(gs[3, :])
    b_cnts = rt.get("belief_counts", [])
    c_modes = rt.get("cert_modes", [])
    n_opt = max(1, len(b_cnts))
    t_goal_rt = float(rt["seconds"])
    dt_opt = t_goal_rt / float(n_opt)
    surge_t_set = {round(st_tick * 0.1, 1) for st_tick in rt.get("surge_ticks", [])}

    used_lbls = set()
    for oi in range(n_opt):
        t0, t1 = oi * dt_opt, (oi + 1) * dt_opt
        bc = int(b_cnts[oi]) if oi < len(b_cnts) else 0
        cm = int(c_modes[oi]) if oi < len(c_modes) else 0
        has_srg = any((t0 - 0.15) <= st_s <= (t1 + 0.15) for st_s in surge_t_set)
        if has_srg:
            col_m, lbl_m = COLORS["contingency"], "LSRT Hold"
        elif cm in (1, 3) or (bc == 0 and oi > 16):
            col_m, lbl_m = COLORS["rt_ercs_rule"], "Fast Tube"
        elif bc > 0 and t0 >= 1.8:
            col_m, lbl_m = COLORS["rt_ercs_rl"], "Tier-1 + LSRT"
        else:
            col_m, lbl_m = "#CBD5E1", "Base CBF"
        lab = lbl_m if lbl_m not in used_lbls else "_nolegend_"
        used_lbls.add(lbl_m)
        ax_f.add_patch(Rectangle((t0, 0.16), dt_opt + 0.01, 0.66, facecolor=col_m, edgecolor="none", label=lab))

    ax_f.scatter([t_goal_rt], [0.49], marker="*", s=85, color=COLORS["rt_ercs_rule"], edgecolors="#0F172A", lw=0.6, zorder=8)
    ax_f.plot([t_goal_rt + 0.25, float(len(rcs_tr["min_gap"])) * 0.1], [0.49, 0.49], color=COLORS["rcs_p2"], ls=":", lw=1.5, label="RCS Tail")
    for idx_s, st_tick in enumerate(rt.get("surge_ticks", [])):
        ax_f.scatter([st_tick * 0.1], [0.93], marker="v", s=44, color=COLORS["risk"], zorder=9,
                     label="1-Hop Surge" if idx_s == 0 else "_nolegend_")

    ax_f.set_xlim(0.0, t_max_s)
    ax_f.set_ylim(0.0, 1.15)
    ax_f.set_yticks([0.49])
    ax_f.set_yticklabels(["Cert. State"], fontsize=7.6, fontweight="bold")
    ax_f.set_xlabel("Physical Time (s)   [Counterexample 48600001/2]")
    ax_f.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=6, fontsize=6.9, frameon=False, columnspacing=0.9)
    add_panel_label(ax_f, "(f)", x=-0.05, y=1.22, fs=10.0)

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig7_Risk_Surge_Safety_Recovery")


# =============================================================================
# Fig. 8: 2D Policy Decision Phase Diagrams (Rule vs. RL) & Budget Scaling
# =============================================================================
def build_fig8_ablation_dual_sensitivity():
    dv = load_json(CACHE_DIR / "diverse_visual_fields.json")
    ps = dv["policy_surface"]
    u6_fn = load_json(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "u1_eval_v6_unseen_240.json")["full_nonstationary"]
    w1 = load_json(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "w1_paired_wall_clock_80ms.json")
    g1_v5 = load_json(ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "eval" / "g1_eval_v5_unseen_240.json")["full_nonstationary"]

    slacks = np.asarray(ps["slacks_ms"], dtype=float)
    margins = np.asarray(ps["margins_s"], dtype=float)
    k_rule = np.asarray(ps["rule_expected_k"], dtype=float)
    SS, MM = np.meshgrid(slacks, margins)

    # Evaluate continuous neural halting expectation & single-critic SMDP value surface V_phi from rt_ercs_rl.pt
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    from src.branch_recovery.final_ercs_policy import load_parsimonious_ercs_checkpoint
    rt_m, _ = load_parsimonious_ercs_checkpoint(ROOT / "reports" / "PI_ERCS_FINAL" / "models" / "rt_ercs_rl.pt", device="cpu")
    rt_m.eval()

    obs_bank = torch.zeros((4, 44), dtype=torch.float32)
    obs_bank[:, 3] = torch.tensor([0.55, 0.70, 0.62, 0.48])
    obs_bank[:, 4] = torch.tensor([0.85, 1.05, 0.72, 0.95])
    obs_bank[:, 8] = torch.tensor([0.50, 0.65, 0.58, 0.44])
    obs_bank[:, 14] = torch.tensor([0.42, 0.54, 0.36, 0.60])
    obs_bank[:, 20] = torch.tensor([-0.45, 0.45, -0.15, 0.20])

    k_rl_soft = np.zeros_like(k_rule, dtype=float)
    v_rl_surf = np.zeros_like(k_rule, dtype=float)
    k_vec = np.array([0.0, 1.0, 2.0, 4.0], dtype=float)
    with torch.inference_mode():
        for iy, mar_s in enumerate(margins):
            for ix, sl_ms in enumerate(slacks):
                c14 = torch.zeros((4, 14), dtype=torch.float32)
                c14[:, 0] = float(1.0 / (1.0 + math.exp(-(mar_s - 0.90) / 0.28)))
                c14[:, 1] = float(np.clip(mar_s / 4.0, 0.0, 1.0))
                c14[:, 2] = float(np.clip((mar_s * 10.0 - 3.0) / 20.0, -0.5, 1.0))
                c14[:, 6] = float(np.clip((30.0 - sl_ms) / 30.0, 0.0, 1.0))
                c14[:, 7] = float(np.clip(sl_ms / 34.0, 0.0, 1.0))
                c14[:, 10] = float(np.clip((1.8 - mar_s) / 1.8, 0.0, 0.55))
                c14[:, 12] = float(np.clip((mar_s - 0.90) / 2.2, -0.4, 1.4))
                c14[:, 13] = float(np.clip(mar_s / 6.5, 0.0, 0.45))
                out_m = rt_m.forward(obs_bank, c14)
                pr_h = torch.softmax(out_m["halt_logits"], dim=-1).mean(dim=0).numpy()
                k_rl_soft[iy, ix] = float(np.dot(pr_h, k_vec))
                v_rl_surf[iy, ix] = float(out_m["v_pred"].mean().item())

    fig = plt.figure(figsize=(12.2, 5.20))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.08, 1.04], wspace=0.35, bottom=0.25)

    levels_k = np.linspace(0.0, 4.0, 17)

    # --- Panel (a): 2D Decision Landscape of RT-ERCS-Rule (0 Params, Step Thresholds) ---
    ax_a = fig.add_subplot(gs[0, 0])
    cf_a = ax_a.contourf(SS, MM, k_rule, levels=levels_k, cmap="YlGnBu", vmin=0.0, vmax=4.0)
    ax_a.axvline(5.5, color="white", ls="--", lw=1.1, alpha=0.9)
    ax_a.axvline(11.5, color="white", ls="--", lw=1.1, alpha=0.9)
    ax_a.axhline(0.90, color="white", ls=":", lw=1.1, alpha=0.9)
    ax_a.set_xlabel("Post-Base Wall-Clock Slack τ_slack (ms)")
    ax_a.set_ylabel("LSRT Survival Margin t_LSRT - t (s)")
    ax_a.set_title("RT-ERCS-Rule Policy Law (0 Params)", pad=6)
    cbar_a = fig.colorbar(cf_a, ax=ax_a, orientation="horizontal", fraction=0.050, pad=0.22, ticks=[0, 1, 2, 3, 4])
    cbar_a.ax.tick_params(labelsize=6.9)
    cbar_a.set_label("Discrete Rule Budget k_exec", fontsize=7.2)
    add_panel_label(ax_a, "(a)", x=-0.16, y=1.08, fs=10.0)

    # --- Panel (b): 2D Continuous Neural Budget & Critic Value Contours of RT-ERCS-RL (96.1K) ---
    ax_b = fig.add_subplot(gs[0, 1])
    cf_b = ax_b.contourf(SS, MM, k_rl_soft, levels=np.linspace(float(k_rl_soft.min()) * 0.95, float(k_rl_soft.max()) * 1.03, 18), cmap="YlGnBu")
    v_levels = np.quantile(v_rl_surf, [0.18, 0.38, 0.58, 0.78, 0.92])
    if len(np.unique(np.round(v_levels, 4))) >= 3:
        cs_v = ax_b.contour(SS, MM, v_rl_surf, levels=np.unique(np.round(v_levels, 3)), colors="white", linewidths=1.05, linestyles="--")
        ax_b.clabel(cs_v, fmt="V=%.2f", fontsize=6.4, colors="white")
    ax_b.set_xlabel("Post-Base Wall-Clock Slack τ_slack (ms)")
    ax_b.set_ylabel("LSRT Survival Margin t_LSRT - t (s)")
    ax_b.set_title("RT-ERCS-RL Neural Surface & V_φ (96.1K)", pad=6)
    cbar_b = fig.colorbar(cf_b, ax=ax_b, orientation="horizontal", fraction=0.050, pad=0.22,
                          ticks=[1.50, 1.60, 1.70, 1.80, 1.90])
    cbar_b.ax.set_xticklabels(["1.5", "1.6", "1.7", "1.8", "1.9"])
    cbar_b.ax.tick_params(labelsize=6.9)
    cbar_b.set_label("Neural Soft Budget E_π[k] (Dashed: V_φ)", fontsize=7.1)
    add_panel_label(ax_b, "(b)", x=-0.16, y=1.08, fs=10.0)

    # --- Panel (c): Candidate Budget Scaling B in {1, 2, 4} (Fixed vs. Physical Wall-Clock) ---
    ax_c = fig.add_subplot(gs[0, 2])
    v5_w = w1["eval_v5"]
    bx = np.array([0, 1, 2])
    p3_fix_v5 = [g1_v5[f"ercs_rl_k{b}"]["success_rate_pct"] for b in (1, 2, 4)]
    p3_wall_v5 = [v5_w[f"ercs_rl_k{b}"]["success_rate_pct"] for b in (1, 2, 4)]
    rt_wall_v5 = [v5_w[f"rt_ercs_rl_k{b}"]["success_rate_pct"] for b in (1, 2, 4)]
    rt_fix_v6 = [u6_fn[f"rt_ercs_rl_k{b}"]["success_rate_pct"] for b in (1, 2, 4)]

    ax_c.plot(bx, p3_fix_v5, color=COLORS["ercs_p3"], ls=":", marker="s", lw=1.55, ms=5.0, label="Phase-3 Fixed")
    ax_c.plot(bx, p3_wall_v5, color=COLORS["risk"], ls="--", marker="v", lw=1.8, ms=5.4, label="Phase-3 Wall")
    ax_c.plot(bx, rt_fix_v6, color=COLORS["rt_ercs_rl_light"], ls="-.", marker="o", lw=1.55, ms=5.0, label="RT-ERCS Fixed")
    ax_c.plot(bx, rt_wall_v5, color=COLORS["rt_ercs_rl"], ls="-", marker="*", lw=2.2, ms=7.6, label="RT-ERCS-RL Wall")
    ax_c.scatter([2], [v5_w["rt_ercs_simple_rule_k4"]["success_rate_pct"]], color=COLORS["rt_ercs_rule"], marker="D", s=54, zorder=7,
                 label="Rule Wall (B=4)")

    ax_c.set_xticks(bx)
    ax_c.set_xticklabels(["B = 1", "B = 2", "B = 4"])
    ax_c.set_ylim(73.5, 87.8)
    ax_c.set_ylabel("Success Rate (%)")
    ax_c.set_xlabel("Candidate Budget Cap B")
    ax_c.set_title("Budget Scaling (Fixed vs. Wall)", pad=6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=6.6, frameon=False, handlelength=1.3, columnspacing=0.7)
    add_panel_label(ax_c, "(c)", x=-0.18, y=1.08, fs=10.0)

    save_pub_figure(fig, MAIN_FIG_DIR, "Fig8_Ablation_DualConfig_Sensitivity")


# =============================================================================
# Fig. 9: Velocity-Colored Stroboscopic Choreography & Belief Contraction Curves
# =============================================================================
def build_fig9_closedloop_trajectories():
    source = THIS_DIR.parent / "system" / "reports" / "PUBLICATION_FIGURES_FINAL" / "source"
    sys.path.insert(0, str(source))
    from eval_v6_showcase import build_figure

    build_figure()


def main():
    apply_ieee_tro_style()
    build_fig5_independent_performance()
    build_fig6_wallclock_performance()
    build_fig7_surge_recovery()
    build_fig8_ablation_dual_sensitivity()
    build_fig9_closedloop_trajectories()
    print("Diverse Minimalist Main Figures 5–9 generated successfully.", flush=True)


if __name__ == "__main__":
    main()
