"""Scenario hooks for a straight-moving car in the left lane."""

from contextlib import contextmanager
from unittest.mock import patch


def build_split(layout, branches, delays):
    from benchmarks.research_v2.scenes import Split

    schedules = {
        seed: {
            "layout": layout["id"],
            "branch": branch,
            "nodes": [[layout["target_initial"][0], y] for y in heights],
        }
        for branch, (seed, heights) in enumerate(
            zip(layout["dynamic_seeds"], layout["target_y_schedules"], strict=True)
        )
    }
    return Split(layout["split"], (layout,), tuple(branches), tuple(delays), schedules)


def car_state(car, time_s):
    x, y, heading, speed = car["start"]
    x = min(x + speed * time_s, car["stop_x"])
    return [x, y, heading, speed if x < car["stop_x"] else 0.0]


@contextmanager
def simulate_left_lane_car(env, car, contacts):
    """Include the car in the range scan and conservative per-tick collision check."""
    import numpy as np
    from src.unstructured_v1.env import OcclusionEnv
    from src.unstructured_v1.geometry import Map

    step = OcclusionEnv.step
    scan = Map.scan
    dt = env.cfg["dt"]
    length = env.cfg["vehicle_length"]
    width = env.cfg["vehicle_width"]

    def body_map(mapping, x0, x1, y):
        x0 -= length / 2
        x1 += length / 2
        y0, y1 = y - width / 2, y + width / 2
        return Map([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], mapping.world)

    def scan_with_car(mapping, state, angles, limit):
        ranges = scan(mapping, state, angles, limit)
        if mapping is not getattr(env, "map", None):
            return ranges
        x, y, _, _ = car_state(car, env.tick * dt)
        return np.minimum(ranges, scan(body_map(mapping, x, x, y), state, angles, limit))

    def step_with_car(current, action):
        if current is not env:
            return step(current, action)
        x0, y, _, _ = car_state(car, env.tick * dt)
        x1, _, _, _ = car_state(car, (env.tick + 1) * dt)
        swept_body = body_map(env.map, x0, x1, y)
        check_static = env.map.rectangle_collision
        contact = False

        def check_vehicle(state, ego_length, ego_width, extra=0.0):
            nonlocal contact
            wall_hit = check_static(state, ego_length, ego_width, extra)
            if not wall_hit and swept_body.rectangle_collision(state, ego_length, ego_width, extra):
                contact = True
            return wall_hit or contact

        with patch.object(env.map, "rectangle_collision", check_vehicle):
            result = step(current, action)
        contacts.append(contact)
        return result

    with patch.object(Map, "scan", scan_with_car), patch.object(OcclusionEnv, "step", step_with_car):
        yield
