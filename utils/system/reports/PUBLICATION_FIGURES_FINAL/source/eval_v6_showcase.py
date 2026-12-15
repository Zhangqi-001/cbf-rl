"""Build Fig. 9 and the demo from fixed-clock eval_v6 branch 1/2 telemetry."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon
import numpy as np

from style_config import apply_ieee_tro_style, compute_visibility_polygon, draw_map_polygons, save_pub_figure


ROOT = Path(__file__).resolve().parents[5]
RESULTS = ROOT / "logs" / "results"
CACHE = RESULTS / "cases" / "telemetry_cache" / "eval_v6_branch12_showcase.json"
FIGURE_STEM = "Fig9_ClosedLoop_Navigation_Trajectories"
VIDEO_NAME = "RT_ERCS_Navigation_Simulation_Demo.mp4"
CASES = (
    (79600015, 1, "Blind crossing", "Active sensing"),
    (79600025, 2, "Narrow passing bay", "M1 outer-line candidate"),
    (79600056, 2, "Two-channel island", "Active sensing and island passage"),
)
INFO_COLOR = "#f59e0b"
TARGET_COLOR = "#b91c1c"
SPEED_COLOR = "#1b4f72"
BELIEF_COLOR = "#64748b"


def extract_cases():
    from types import SimpleNamespace

    sys.path.insert(0, str(ROOT / "train"))
    from export_rt_ercs_episode import run_episode

    dataset_path = ROOT / "data" / "eval_v6" / "eval_v6.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    layouts = {row["id"]: row for row in dataset["layouts"]}
    system = ROOT / "utils" / "system"
    locked = json.loads((system / "configs" / "final_ercs_rl.json").read_text(encoding="utf-8"))
    checkpoint = system / locked["checkpoints"]["rl_policy_path"]
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != locked["checkpoints"]["rl_policy_sha256"]:
        raise ValueError("The showcase requires the locked RT-ERCS-RL checkpoint.")
    episodes = []
    for layout, branch, _, _ in CASES:
        args = SimpleNamespace(layout=layout, branch=branch, controller="rl", delay_ms=100,
                               stress="full_nonstationary", save_planner_trace=True)
        episode = run_episode(args, dataset, layouts[layout])
        episodes.append(episode)
        print(f"Recorded {episode['case']}: {episode['seconds']:.1f} s", flush=True)
    CACHE.write_text(json.dumps({
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": digest,
        "episodes": episodes,
    }, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def load_cases():
    episodes = json.loads(CACHE.read_text(encoding="utf-8"))["episodes"]
    if [(e["layout"], e["branch"]) for e in episodes] != [row[:2] for row in CASES]:
        raise ValueError("Showcase telemetry does not match the selected cases.")
    for episode in episodes:
        if not episode["goal"] or episode["contact"] or episode["first_detection_tick"] is None:
            raise ValueError(f"Incomplete or invalid showcase episode {episode['case']}.")
    return episodes


def sensing_intervals(episode):
    from itertools import groupby

    reveal = episode["first_detection_tick"]
    # The recorded selection determines the next applied command.
    ticks = [
        row["tick"] + 1 for row in episode["planner_trace"]
        if row["accepted"] and row["tick"] + 1 <= reveal
        and row["selection"] == "uncertified_information_maneuver"
    ]
    for _, group in groupby(enumerate(ticks), key=lambda item: item[1] - item[0]):
        times = [tick * episode["dt_seconds"] for _, tick in group]
        yield times[0], times[-1] + episode["dt_seconds"] / 2


def outer_line_tick(episode):
    accepted = {row["tick"] for row in episode["planner_trace"]
                if row["accepted"] and row["selection"] == "adaptive_finite"}
    return next((row["tick"] for row in episode["rt_ercs_search_trace"]
                 if row["winning_mode"] == 1 and row["tick"] in accepted), None)


def draw_showcase(episodes, *, video=False):
    apply_ieee_tro_style()
    figure = plt.figure(figsize=(12, 6.75), dpi=160)
    grid = figure.add_gridspec(2, 3, left=0.07, right=0.94, top=0.87 if video else 0.93,
                               bottom=0.19, hspace=0.40, wspace=0.36, height_ratios=[1.42, 1])
    if video:
        figure.suptitle("RT-ERCS-RL on unseen eval_v6 scenarios", fontsize=14, fontweight="bold", y=0.974)
        clock = figure.text(0.5, 0.925, "", ha="center", fontsize=8)
    panels = []
    for col, (episode, (_, _, family, behavior)) in enumerate(zip(episodes, CASES, strict=True)):
        dt = episode["dt_seconds"]
        times = np.asarray(episode["ticks"]) * dt
        ego = np.asarray(episode["state"])
        target = np.asarray(episode["target_xy"])
        reveal = episode["first_detection_tick"]
        reveal_idx = episode["ticks"].index(reveal)
        geometry = episode["layout_geom"]
        polygons = geometry["polygons"]
        world = geometry.get("world", [22, 16])
        map_ax = figure.add_subplot(grid[0, col])
        draw_map_polygons(map_ax, polygons, world)
        map_ax.set(title=f"({chr(97 + col)}) {family} · {episode['case']}",
                   xlabel="x (m)", ylabel="y (m)" if col == 0 else "")
        map_ax.text(0.02, 0.96, behavior, transform=map_ax.transAxes, va="top", fontsize=7)
        map_ax.scatter(*episode["goal_xy"], marker="*", s=65, color="#15803d", zorder=9)
        map_ax.scatter(*geometry["start"][:2], s=15, color="#0f172a", zorder=8)
        view = Polygon([(0, 0)], facecolor="#bae6fd", edgecolor="#0284c7", alpha=0.45, lw=0.6, zorder=1)
        map_ax.add_patch(view)
        target_path, = map_ax.plot([], [], ":", color=TARGET_COLOR, lw=1.4, zorder=4)
        disk = Circle((0, 0), episode["target_radius_m"], lw=1, zorder=9)
        map_ax.add_patch(disk)
        segments = np.stack([ego[:-1, :2], ego[1:, :2]], axis=1)
        speeds = (ego[:-1, 3] + ego[1:, 3]) / 2
        trail = LineCollection([], cmap="viridis", norm=plt.Normalize(0, 2), lw=2.8, zorder=6)
        map_ax.add_collection(trail)
        ego_dot, = map_ax.plot([], [], "o", color=SPEED_COLOR, ms=3.6, zorder=8)
        detection_marker = map_ax.scatter(*ego[reveal_idx, :2], marker="D", s=28,
                                          facecolors="white", edgecolors=SPEED_COLOR, zorder=8)
        outer = outer_line_tick(episode)
        outer_marker = None
        if outer is not None:
            outer_marker = map_ax.scatter(*ego[episode["ticks"].index(outer), :2],
                                          marker="^", s=34, color="#9a3412", zorder=9)

        time_ax = figure.add_subplot(grid[1, col])
        belief_ax = time_ax.twinx()
        belief_ax.patch.set_visible(False)
        belief_ax.fill_between(times, episode["active_belief_edges"], step="post", color=BELIEF_COLOR, alpha=0.24)
        belief_ax.set_ylim(bottom=0)
        belief_ax.set_ylabel("Active belief edges" if col == 2 else "", color=BELIEF_COLOR, fontsize=7.5)
        belief_ax.tick_params(axis="y", colors=BELIEF_COLOR, labelsize=7)
        time_ax.plot(times, ego[:, 3], color=SPEED_COLOR, lw=1.6)
        for start, end in sensing_intervals(episode):
            time_ax.axvspan(start, end, color=INFO_COLOR, alpha=0.2, lw=0)
        time_ax.axvline(times[reveal_idx], color=SPEED_COLOR, ls="--", lw=1)
        if outer is not None:
            time_ax.axvline(outer * dt, color="#9a3412", ls=":", lw=1.25)
        time_ax.set(title=f"({chr(100 + col)}) {episode['seconds']:.1f} s · wait {episode['waiting_s']:.1f} s",
                    xlim=(0, times[-1]), ylim=(0, 2.1), xlabel="Simulation time (s)",
                    ylabel="Speed (m/s)" if col == 0 else "")
        cursor = time_ax.axvline(0, color="#0f172a", lw=1.1) if video else None
        panels.append((episode, times, ego, target, reveal_idx, polygons, world, view, target_path,
                       disk, segments, speeds, trail, ego_dot, cursor, detection_marker, outer_marker, outer))

    color_ax = figure.add_axes([0.075, 0.065, 0.20, 0.020])
    figure.colorbar(trail, cax=color_ax, orientation="horizontal", ticks=[0, 1, 2],
                    label="Ego path speed (m/s)")
    figure.legend(handles=[
        Line2D([], [], color=TARGET_COLOR, ls=":", label="Target path"),
        Patch(facecolor="#bae6fd", edgecolor="#0284c7", label="LiDAR line of sight"),
        Line2D([], [], color=SPEED_COLOR, ls="--", marker="D", markerfacecolor="white",
               label="First detection"),
        Patch(facecolor=INFO_COLOR, alpha=0.25, label="Information maneuver"),
        Line2D([], [], color="#9a3412", ls=":", marker="^", label="M1 accepted"),
        Patch(facecolor=BELIEF_COLOR, alpha=0.24, label="Active belief edges"),
    ], loc="lower left", bbox_to_anchor=(0.32, 0.025), ncol=3, frameon=False, fontsize=7)

    def update(time=None):
        if video:
            clock.set_text(f"Fixed clock · 100 ms delay · simulation time {time:.1f} s")
        for (episode, times, ego, target, reveal_idx, polygons, world, view, target_path,
             disk, segments, speeds, trail, ego_dot, cursor, detection_marker, outer_marker, outer) in panels:
            end = len(times) - 1 if time is None else max(0, np.searchsorted(times, time + 1e-8, side="right") - 1)
            focus = reveal_idx if time is None else end
            view.set_xy(compute_visibility_polygon(ego[focus, :2], polygons, world,
                                                   max_range=episode["sensor_range_m"], n_rays=240))
            trail.set_segments(segments[:end])
            trail.set_array(speeds[:end])
            target_path.set_data(target[:end + 1, 0], target[:end + 1, 1])
            disk.center = tuple(target[focus])
            seen = episode["target_detected"][focus]
            disk.set(facecolor="#fca5a5" if seen else "none",
                     edgecolor=TARGET_COLOR if seen else BELIEF_COLOR,
                     linestyle="-" if seen else "--")
            ego_dot.set_data([ego[focus, 0]], [ego[focus, 1]])
            detection_marker.set_visible(end >= reveal_idx)
            if outer_marker is not None:
                outer_marker.set_visible(episode["ticks"][end] >= outer)
            if cursor is not None:
                cursor.set_xdata([times[focus], times[focus]])

    return figure, update


def build_figure():
    figure, update = draw_showcase(load_cases())
    update()
    save_pub_figure(figure, RESULTS / "figures" / "main", FIGURE_STEM)


def build_video():
    import cv2

    episodes = load_cases()
    figure, update = draw_showcase(episodes, video=True)
    out = RESULTS / "cases" / VIDEO_NAME
    fps = 20
    dt = episodes[0]["dt_seconds"]
    ticks = max(len(episode["ticks"]) for episode in episodes)
    with TemporaryDirectory(dir=out.parent) as folder:
        temporary = Path(folder) / out.name
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, figure.canvas.get_width_height())
        if not writer.isOpened():
            raise RuntimeError("Could not open the showcase MP4 writer.")
        try:
            for tick in range(1, ticks + 1):
                update(tick * dt)
                figure.canvas.draw()
                frame = cv2.cvtColor(np.asarray(figure.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
                for _ in range(round(fps * dt)):
                    writer.write(frame)
            for _ in range(fps):
                writer.write(frame)
        finally:
            writer.release()
            plt.close(figure)
        temporary.replace(out)
    print(f"[EXPORTED 1080p MP4] {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Rerun the three episodes before rendering.")
    parser.add_argument("--extract-only", action="store_true", help="Rerun the episodes and save their telemetry.")
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args()
    if args.extract or args.extract_only:
        extract_cases()
    if not args.extract_only:
        build_figure()
        if not args.figure_only:
            build_video()
