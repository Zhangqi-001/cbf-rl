"""The existing bounded-speed arc integrator for one scalar trajectory."""

from math import cos, pi, sin

import numpy as np


def prediction(state, controls, cfg):
    controls = np.asarray(controls, dtype=float)
    path = np.empty((len(controls) + 1, 4), dtype=float)
    path[0] = state
    x, y, theta, speed = map(float, state)
    dt, vmax = float(cfg["dt"]), float(cfg["vmax"])
    for index, command in enumerate(controls):
        acceleration, curvature = map(float, command)
        active = dt
        if acceleration < -1e-15:
            active = min(active, speed / -acceleration)
        if acceleration > 1e-15:
            active = min(active, (vmax - speed) / acceleration)
        active = max(0., active)
        next_speed = min(vmax, max(0., speed + acceleration * active))
        distance = speed * active + .5 * acceleration * active ** 2
        distance += next_speed * (dt - active)
        angle = theta + curvature * distance
        if abs(curvature) > 1e-9:
            x += (sin(angle) - sin(theta)) / curvature
            y += (cos(theta) - cos(angle)) / curvature
        else:
            x += distance * cos(theta)
            y += distance * sin(theta)
        theta, speed = (angle + pi) % (2 * pi) - pi, next_speed
        path[index + 1] = [x, y, theta, speed]
    return path
