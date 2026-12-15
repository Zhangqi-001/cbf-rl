"""Unified IEEE Transactions on Robotics (T-RO) / IEEE TCST Visual Style & Geometry Primitives
for the RT-ERCS Publication Figure Suite (`reports/PUBLICATION_FIGURES_FINAL`).

Color Contract (Strict User Specification + Colorblind-Safe Low-Saturation Academic Palette):
  - RT-ERCS-RL (Proposed Learned):     Deep Navy / Sapphire Blue   (#1B4F72 / #21618C)
  - RT-ERCS-Rule (Equal-Engine Rule):  Teal / Bluish-Green         (#117864 / #148F77)
  - Contingency / LSRT Tier-2 Ladder:  Warm Amber-Orange           (#D97706 / #E67E22)
  - Risk Surge / 80ms Overrun / Hazard:Muted Crimson Red           (#C0392B / #D64541)
  - Baselines & Ablations:             Coherent Muted Slates/Earth (#5D6D7E, #7F8C8D, #8E5B3A, #7D5BA6)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon, Rectangle, Wedge


PUB_ROOT = Path("reports") / "PUBLICATION_FIGURES_FINAL"
MAIN_FIG_DIR = PUB_ROOT / "figures" / "main"
SUPP_FIG_DIR = PUB_ROOT / "figures" / "supplementary"
TABLE_DIR = PUB_ROOT / "tables"
CAPTION_DIR = PUB_ROOT / "captions"
SOURCE_DIR = PUB_ROOT / "source"
CACHE_DIR = SOURCE_DIR / "telemetry_cache"
VIDEO_DIR = PUB_ROOT / "video"

# Reference double-column canvas width (11.2 in -> scales to 7.16 in IEEE \textwidth at ~0.64x,
# giving crisp 6.5–8.0 pt final print typography and generous Matplotlib marker/box proportions)
IEEE_SINGLE_COL_IN = 5.40
IEEE_DOUBLE_COL_IN = 11.20

# Semantic Low-Saturation Academic Palette
COLORS = {
    "rt_ercs_rl":          "#1B4F72",  # Deep Navy Blue (RT-ERCS-RL)
    "rt_ercs_rl_light":    "#5499C7",  # Soft Blue fill/accent
    "rt_ercs_rl_pale":     "#EBF5FB",
    "rt_ercs_rule":        "#117864",  # Teal / Bluish-Green (RT-ERCS-Rule)
    "rt_ercs_rule_light":  "#48C9B0",
    "rt_ercs_rule_pale":   "#E8F8F5",
    "contingency":         "#D97706",  # Warm Amber-Orange (Tier-2 LSRT Contingency)
    "contingency_light":   "#F59E0B",
    "contingency_pale":    "#FEF3C7",
    "risk":                "#C0392B",  # Muted Crimson Red (Risk Surge / Overrun / Collision)
    "risk_light":          "#E74C3C",
    "risk_pale":           "#FADBD8",
    "ercs_p3":             "#8E5B3A",  # Warm Bronze / Sienna (Phase-3 Unoptimized Engine)
    "rcs_p2":              "#9A7D0A",  # Muted Ochre (Phase-2 Per-Step Bi-Level)
    "cs_p1":               "#5D6D7E",  # Steel Slate (Phase-1 Single-Layer Tube)
    "at_prior":            "#4A6572",  # Cool Slate-Teal (Prior AT-LAH-SBG-RL)
    "sc_pdo":              "#7D5BA6",  # Muted Lavender-Slate (SC-PDO Dual RL)
    "no_gate":             "#B06D94",  # Muted Rose-Mauve (w/o Marginal-VoC Gate)
    "warm_start":          "#6E8B3D",  # Muted Olive (Untrained Warm-Start)
    "nonlearned":          "#616A6B",  # Neutral Charcoal (Non-Learned Ada+Skip)
    "sota_dmps":           "#718096",
    "sota_bsp":            "#5A67D8",
    "sota_icem":           "#805AD5",
    "sota_frenetix":       "#975A16",
    "sota_safe_rl":        "#A0AEC0",
    "obstacle_fill":       "#E2E8F0",
    "obstacle_edge":       "#475569",
    "fov_fill":            "#E0F2FE",
    "fov_edge":            "#0284C7",
    "grid":                "#CBD5E1",
    "text":                "#1E293B",
}

METHOD_STYLE = {
    "rt_ercs_rl_k4":          dict(label="RT-ERCS-RL (B=4)", color=COLORS["rt_ercs_rl"], marker="*", ls="-", lw=2.0),
    "rt_ercs_rl_k2":          dict(label="RT-ERCS-RL (B=2)", color="#2874A6", marker="o", ls="-", lw=1.6),
    "rt_ercs_rl_k1":          dict(label="RT-ERCS-RL (B=1)", color="#5499C7", marker="s", ls="-", lw=1.5),
    "rt_ercs_simple_rule_k4": dict(label="RT-ERCS-Rule (B=4)", color=COLORS["rt_ercs_rule"], marker="D", ls="--", lw=1.85),
    "rt_ercs_sc_pdo_rl_k4":   dict(label="RT-ERCS + SC-PDO", color=COLORS["sc_pdo"], marker="v", ls="-.", lw=1.45),
    "rt_ercs_init_k4":        dict(label="RT-ERCS Warm-Start", color=COLORS["warm_start"], marker="^", ls=":", lw=1.45),
    "rt_ercs_no_marginal_gate_k4": dict(label="RT-ERCS w/o VoC Gate", color=COLORS["no_gate"], marker="P", ls="-.", lw=1.45),
    "ercs_rl_k4":             dict(label="Phase-3 ERCS-RL (B=4)", color=COLORS["ercs_p3"], marker="s", ls="--", lw=1.55),
    "rcs_smdp_rl_k4":         dict(label="RCS-SMDP-RL (Per-Step T2)", color=COLORS["rcs_p2"], marker="^", ls="-.", lw=1.45),
    "cs_smdp_rl_k4":          dict(label="CS-SMDP-RL (Single-Layer)", color=COLORS["cs_p1"], marker="o", ls=":", lw=1.45),
    "at_lah_sbg_rl_k4":       dict(label="AT-LAH-SBG-RL", color=COLORS["at_prior"], marker="h", ls="-.", lw=1.4),
    "nonlearned_ada_skip_k4": dict(label="Non-Learned Ada+Skip", color=COLORS["nonlearned"], marker="o", ls=":", lw=1.35),
}


def apply_ieee_tro_style():
    """Configure Matplotlib exclusively for IEEE T-RO / IEEE TCST vector & 600-DPI print figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",   # Editable text in SVG
        "pdf.fonttype": 42,       # Editable TrueType text in PDF (Type 42)
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.grid": True,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.92,
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 600,
    })


def save_pub_figure(fig, out_dir: Path, stem: str, dpi: int = 600):
    """Export figure simultaneously to editable PDF, editable SVG, and 600-DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"[EXPORTED 600-DPI PNG + PDF + SVG] {out_dir.name}/{stem}", flush=True)


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.07, fs: float = 8.8):
    """Standard IEEE bold subfigure tag (a), (b), ..."""
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=fs,
        fontweight="bold",
        color="#0F172A",
        va="top",
        ha="left",
    )


def draw_map_polygons(ax, polygons, world=(22.0, 16.0), fc=COLORS["obstacle_fill"], ec=COLORS["obstacle_edge"], lw=0.8):
    for poly in polygons:
        pts = np.asarray(poly, dtype=float)
        ax.add_patch(MplPolygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.set_xlim(0.0, float(world[0]))
    ax.set_ylim(0.0, float(world[1]))
    ax.set_aspect("equal", adjustable="box")


def draw_vehicle_box(ax, x: float, y: float, heading: float, length: float = 0.92, width: float = 0.56,
                     fc: str = COLORS["rt_ercs_rl"], ec: str = "#0F172A", alpha: float = 0.95, zorder: int = 8):
    """Draw oriented 2D robot/vehicle chassis polygon with heading arrow."""
    c, s = math.cos(heading), math.sin(heading)
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=float)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    pts = local @ rot.T + np.array([x, y])
    ax.add_patch(MplPolygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=0.85, alpha=alpha, zorder=zorder))
    nose = np.array([x + 0.65 * hl * c, y + 0.65 * hl * s])
    ax.plot([x, nose[0]], [y, nose[1]], color="white", lw=1.0, zorder=zorder + 1)


def draw_capsule(ax, p1, p2, radius: float, fc: str, ec: str = "none", alpha: float = 0.25, lw: float = 0.6, zorder: int = 3):
    """Draw a 2D Minkowski line-segment capsule (OA-MPC style reachable set)."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    v = p2 - p1
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        ax.add_patch(Circle(p1, radius, facecolor=fc, edgecolor=ec, alpha=alpha, lw=lw, zorder=zorder))
        return
    ang = math.atan2(v[1], v[0])
    n_angles = 12
    a1 = np.linspace(ang - 0.5 * math.pi, ang + 0.5 * math.pi, n_angles)
    a2 = np.linspace(ang + 0.5 * math.pi, ang + 1.5 * math.pi, n_angles)
    arc2 = np.column_stack([p2[0] + radius * np.cos(a1), p2[1] + radius * np.sin(a1)])
    arc1 = np.column_stack([p1[0] + radius * np.cos(a2), p1[1] + radius * np.sin(a2)])
    poly = np.vstack([arc2, arc1])
    ax.add_patch(MplPolygon(poly, closed=True, facecolor=fc, edgecolor=ec, alpha=alpha, linewidth=lw, zorder=zorder))


def compute_visibility_polygon(origin_xy, polygons, world=(22.0, 16.0), max_range: float = 11.5, n_rays: int = 240) -> np.ndarray:
    """Exact 2D ray-polygon intersection for LiDAR visible FOV fan visualization."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    segs = []
    for poly in polygons:
        pts = np.asarray(poly, dtype=float)
        m = len(pts)
        for i in range(m):
            segs.append((pts[i], pts[(i + 1) % m]))
    w, h = float(world[0]), float(world[1])
    box = [np.array([0.0, 0.0]), np.array([w, 0.0]), np.array([w, h]), np.array([0.0, h])]
    for i in range(4):
        segs.append((box[i], box[(i + 1) % 4]))

    p1s = np.array([s[0] for s in segs], dtype=float)  # (S, 2)
    p2s = np.array([s[1] for s in segs], dtype=float)
    ds = p2s - p1s  # (S, 2)
    qp = p1s - np.array([ox, oy])

    angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    out = np.empty((n_rays, 2), dtype=float)
    for k, ang in enumerate(angles):
        rx, ry = math.cos(ang), math.sin(ang)
        # Ray: o + t * r (t >= 0); Segment: p1 + u * ds (0 <= u <= 1)
        r_cross_s = rx * ds[:, 1] - ry * ds[:, 0]
        valid = np.abs(r_cross_s) > 1e-10
        t_min = max_range
        if np.any(valid):
            rc = r_cross_s[valid]
            qpv = qp[valid]
            dsv = ds[valid]
            t = (qpv[:, 0] * dsv[:, 1] - qpv[:, 1] * dsv[:, 0]) / rc
            u = (qpv[:, 0] * ry - qpv[:, 1] * rx) / rc
            hit = (t >= 0.0) & (t < t_min) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
            if np.any(hit):
                t_min = float(np.min(t[hit]))
        out[k, 0] = ox + t_min * rx
        out[k, 1] = oy + t_min * ry
    return out


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Exact 95% Wilson binomial confidence interval in percentage [0, 100]."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))
