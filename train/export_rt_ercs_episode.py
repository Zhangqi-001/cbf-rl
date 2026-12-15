"""Run one benchmark or local scenario and export its telemetry and video replay."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_ROOT = ROOT / "utils" / "system"
CONTROLLERS = {"rl": "rt_ercs_rl", "rule": "rt_ercs_simple_rule"}


def run_episode(args, dataset, layout):
    # The packaged telemetry extractor resolves its inputs from the system root.
    os.chdir(SYSTEM_ROOT)
    sys.path[:0] = [
        str(SYSTEM_ROOT),
        str(SYSTEM_ROOT / "reports" / "PUBLICATION_FIGURES_FINAL" / "source"),
    ]
    from extract_rich_telemetry import init_split, load_all_models, run_rich_rollout, stage

    models = load_all_models()
    car = layout.get("left_lane_car")
    split_name = layout["split"] if car else "eval_v6"
    if car:
        from src.branch_recovery import approach_experiment
        from src.branch_recovery.final_ercs_shield import (
            RealtimeERCSEnv, RealtimeERCSReplayFilter, RealtimeERCSWallFilter,
        )
        from local_three_lane import build_split, car_state, simulate_left_lane_car

        custom_split = build_split(layout, dataset["branch_order"], dataset["delays_ms"])
        with (
            patch.object(approach_experiment, "load_split", return_value=custom_split),
            patch.multiple(stage, EACREnv=RealtimeERCSEnv,
                           ProtectedReplayFilter=RealtimeERCSReplayFilter,
                           ProtectedWallFilter=RealtimeERCSWallFilter),
        ):
            stage.initialize(split_name, "fixed", stage.CONFIG, False, protect_window=True)
    else:
        init_split(split_name)
    env = stage.EX.env
    advance = env.advance
    target_positions = []
    target_detected = []
    observation_dropped = []
    active_belief_edges = []
    car_contacts = []
    candidate_checks = []

    def record_target():
        result = advance()
        target_positions.append(env.target[:2].tolist() if env.hidden_exists else None)
        target_detected.append(bool(env.update.get("detection", False)))
        observation_dropped.append(bool(env.update.get("observation_dropped", False)))
        active_belief_edges.append(len(env.belief.active))
        return result

    try:
        traffic = simulate_left_lane_car(env, car, car_contacts) if car else nullcontext()
        candidate_trace = nullcontext()
        if args.save_planner_trace:
            from src.branch_recovery import ercs_realtime_engine

            certify = ercs_realtime_engine.certify_single_candidate_incremental

            def record_candidate(shield, tick, kin, **kwargs):
                result = certify(shield, tick, kin, **kwargs)
                candidate_checks.append({
                    "decision_tick": int(tick),
                    "cleared_conflict": bool(kin["cleared"]),
                    "stopped_at_end": bool(kin["parked_end"]),
                    "result": result["fail_stage"],
                    "first_fail_step": result["first_fail_step"],
                })
                return result

            candidate_trace = patch.object(
                ercs_realtime_engine, "certify_single_candidate_incremental", record_candidate,
            )

        with traffic, candidate_trace, patch.object(env, "advance", record_target):
            episode = run_rich_rollout(
                models, args.layout, args.branch, args.delay_ms, args.stress,
                CONTROLLERS[args.controller],
            )
        trace = env.execution_trace
        episode.update(
            split=split_name,
            clock="fixed",
            stress_seed_offset=7001,
            dt_seconds=float(env.cfg["dt"]),
            target_radius_m=float(env.cfg["target_radius"]),
            sensor_range_m=float(env.cfg["sensor_range"]),
            ticks=[row["tick"] for row in trace],
            state=[row["state"] for row in trace],
            target_xy=target_positions,
            target_detected=target_detected,
            observation_dropped=observation_dropped,
            active_belief_edges=active_belief_edges,
            first_detection_tick=next((row["tick"] for row in trace if row["revealed"]), None),
            controls=[row["executed"] for row in trace],
            min_gap=[row["minimum_gap_m"] for row in trace],
            option_belief_counts=episode.pop("belief_counts"),
            option_cert_modes=episode.pop("cert_modes"),
        )
        if car:
            dt = episode["dt_seconds"]
            episode.update(
                vehicle_length_m=float(env.cfg["vehicle_length"]),
                vehicle_width_m=float(env.cfg["vehicle_width"]),
                left_lane_car_state=[car_state(car, tick * dt) for tick in episode["ticks"]],
                left_lane_car_contact=car_contacts,
            )
        if args.save_planner_trace:
            requests = {p["serial"]: int(p["option"][0]) for p in env.requests}
            episode["applied_option_mode"] = [requests.get(row["active_request"]) for row in trace]
            episode["opposite_channel_used"] = bool(env.safety.on_opp_latched)
            episode["candidate_certification_trace"] = candidate_checks
            episode["planner_trace"] = [
                {
                    "tick": row["tick"],
                    "accepted": check["accepted"],
                    "selection": check["selection"],
                    "finite_moving": check["finite_moving"],
                    "invariant_moving": check["invariant_moving"],
                    "forward_eligible": check["forward_eligible"],
                    "proposed_input": check["proposed_input"],
                }
                for row in trace
                if (check := row.get("checked_at_next_boundary")) is not None
            ]
            episode["rt_ercs_search_trace"] = [
                {
                    "tick": int(record["tick"]),
                    "halt_action": int(record["halt_act"]),
                    "checked_candidates": int(record["eval_depth"]),
                    "winning_mode": int(record["winning_head"]),
                }
                for record in env.safety.smdp_records
                if record["use_halt"]
            ]
        return episode
    finally:
        stage.EX.context.close()


def render_video(episode, path, *, show_target_geometry=False, show_visibility=False):
    import cv2
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon

    sys.path.insert(0, str(ROOT / "utils" / "plotting"))
    from style_config import compute_visibility_polygon, draw_map_polygons, draw_vehicle_box

    figure = Figure(figsize=(9.6, 7.2), dpi=100, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    layout = episode["layout_geom"]
    polygons = layout["polygons"]
    world = layout.get("world", (22, 16))
    draw_map_polygons(ax, polygons, world=world)
    traffic_states = episode.get("left_lane_car_state")
    if traffic_states is not None:
        lane_centers = layout["lane_centers_y"]
        entry, exit_ = layout["intersection_x"]
        for low, high in zip(lane_centers[:-1], lane_centers[1:], strict=True):
            divider = (low + high) / 2
            for x0, x1 in ((0, entry), (exit_, world[0])):
                ax.plot([x0, x1], [divider, divider], "--", color="#94a3b8", lw=1, zorder=3)
        ax.plot([], [], "s", color="#d97706", label="Slow car", zorder=6)
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.scatter(*episode["goal_xy"], marker="*", s=170, color="#15803d", label="Goal", zorder=5)
    trail, = ax.plot([], [], color="#1b4f72", lw=2, label="Robot path", zorder=5)
    target, = ax.plot([], [], "o", color="#b91c1c", label="Moving target", zorder=6)
    target_disk = None
    if show_target_geometry:
        radius = episode["target_radius_m"]
        target_disk = Circle(
            (0, 0), radius, facecolor="#fca5a5", edgecolor="#b91c1c",
            linewidth=1.5, zorder=6,
            label=f"Target footprint (r = {radius:g} m)",
        )
        ax.add_patch(target_disk)
        target.set(markersize=3, label="_nolegend_", zorder=7)
    if show_visibility:
        sensor_range = episode["sensor_range_m"]
        view = Polygon(
            [(0, 0)], facecolor="#bae6fd", edgecolor="#0284c7", alpha=0.55,
            linewidth=1, zorder=1, label=f"LiDAR line of sight ({sensor_range:g} m)",
        )
        ax.add_patch(view)
        sightline, = ax.plot([], [], color="#0369a1", linestyle=":", linewidth=1.2, zorder=4)
        ax.plot([], [], "o", color="#64748b", label="Target not observed (ground truth)")
        status = ax.text(
            0.02, 0.02, "", transform=ax.transAxes, zorder=12, fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.95, "pad": 5},
        )
    ax.legend(loc="upper right")

    states = np.asarray(episode["state"])
    dt = episode["dt_seconds"]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1 / dt, canvas.get_width_height())
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {path}")
    controller = "RT-ERCS-RL" if episode["gen_mode"] == CONTROLLERS["rl"] else "RT-ERCS-Rule"
    try:
        samples = zip(episode["ticks"], states, episode["target_xy"], strict=True)
        for index, (tick, state, target_xy) in enumerate(samples):
            trail.set_data(states[:index + 1, 0], states[:index + 1, 1])
            if target_xy is None:
                target.set_data([], [])
            else:
                target.set_data([target_xy[0]], [target_xy[1]])
            if target_disk is not None:
                target_disk.set_visible(target_xy is not None)
                if target_xy is not None:
                    target_disk.center = tuple(target_xy)
            if show_visibility:
                view.set_xy(compute_visibility_polygon(
                    state[:2], polygons, world, max_range=sensor_range, n_rays=360,
                ))
                detected = episode["target_detected"][index]
                if target_xy is None:
                    message = "No moving target"
                elif detected:
                    message = "Target detected"
                elif episode["observation_dropped"][index]:
                    message = "LiDAR frame dropped"
                elif np.linalg.norm(state[:2] - target_xy) > sensor_range:
                    message = "Target outside LiDAR range"
                else:
                    message = "Target occluded"

                first_tick = episode["first_detection_tick"]
                if first_tick is not None and tick >= first_tick:
                    message += f" | First detection: {first_tick * dt:.1f} s"
                status.set_text(message)
                target.set_color("#b91c1c" if detected else "#64748b")
                if target_disk is not None:
                    target_disk.set(
                        facecolor="#fca5a5" if detected else "none",
                        edgecolor="#b91c1c" if detected else "#64748b",
                        linestyle="-" if detected else "--",
                    )
                if detected and target_xy is not None:
                    sightline.set_data([state[0], target_xy[0]], [state[1], target_xy[1]])
                else:
                    sightline.set_data([], [])
            if traffic_states is None:
                draw_vehicle_box(ax, *state[:3])
            else:
                length = episode["vehicle_length_m"]
                width = episode["vehicle_width_m"]
                draw_vehicle_box(ax, *state[:3], length=length, width=width)
                draw_vehicle_box(ax, *traffic_states[index][:3], length=length, width=width,
                                 fc="#d97706")
            ax.set_title(f"{controller} · {episode['case']} · t = {tick * dt:.1f} s")
            canvas.draw()
            writer.write(cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR))
            ax.patches[-1].remove()
            ax.lines[-1].remove()
            if traffic_states is not None:
                ax.patches[-1].remove()
                ax.lines[-1].remove()
    finally:
        writer.release()


def main():
    dataset = json.loads((ROOT / "data" / "eval_v6" / "eval_v6.json").read_text(encoding="utf-8"))
    branches = dataset["branch_order"]
    layouts = {row["id"]: row for row in dataset["layouts"]}
    custom_layout = json.loads((ROOT / "data" / "local_three_lane_crossing.json").read_text(encoding="utf-8"))
    layouts[custom_layout["id"]] = custom_layout
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-scenes", action="store_true")
    parser.add_argument("--layout", type=int, default=79600000)
    parser.add_argument("--branch", type=int, choices=range(len(branches)), default=3)
    parser.add_argument("--delay-ms", type=int, choices=dataset["delays_ms"], default=100)
    parser.add_argument("--stress", choices=("nominal", "full_nonstationary", "concurrent_surge_burst"),
                        default="full_nonstationary")
    parser.add_argument("--controller", choices=CONTROLLERS, default="rl")
    parser.add_argument("--show-target-geometry", action=argparse.BooleanOptionalAction, default=False,
                        help="Draw the moving target's physical footprint in the video replay.")
    parser.add_argument("--show-visibility", action=argparse.BooleanOptionalAction, default=False,
                        help="Show LiDAR line of sight, occlusion, and target detections in the video.")
    parser.add_argument("--save-planner-trace", action="store_true",
                        help="Save per-tick safety and RT-ERCS candidate-check decisions in the JSON.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "local_episodes")
    args = parser.parse_args()

    if args.list_scenes:
        for row in layouts.values():
            print(row["id"], row["family"], row["motif"])
        print("Branches:", ", ".join(f"{i}={name}" for i, name in enumerate(branches)))
        return
    if args.layout not in layouts:
        parser.error(f"Unknown layout {args.layout}. Use --list-scenes.")

    output = args.out_dir.resolve()
    episode = run_episode(args, dataset, layouts[args.layout])
    episode["branch_name"] = branches[args.branch]
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{args.layout}_b{args.branch}_{args.controller}_", dir=output))
    json_path = run_dir / "episode.json"
    json_path.write_text(json.dumps(episode, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Telemetry: {json_path}", flush=True)
    video_path = run_dir / "episode.mp4"
    render_video(episode, video_path, show_target_geometry=args.show_target_geometry,
                 show_visibility=args.show_visibility)
    print(f"Video: {video_path}", flush=True)


if __name__ == "__main__":
    main()
