"""Isolated transfer hypothesis: use measured travel direction as model yaw.

The unicycle state yaw represents the velocity direction. Native chassis yaw
and that direction differ under steering. This adapter keeps native physics,
the action queue, and every safety check; physical contact stays Bullet-based.
"""

from collections import Counter

import numpy as np

from src.unstructured_v1.geometry import move, wrap


COUNTS = Counter()


def install():
    from . import metadrive_physical_bridge as bridge_module
    from . import metadrive_contract_task as task_module
    cls = bridge_module.NativePhysicalBridge
    old_state, old_scan = cls.state, cls.scan
    old_encode = bridge_module.encode_control

    def state(self):
        value = old_state(self)
        velocity = np.asarray(self.native_env.agent.velocity)
        if np.linalg.norm(velocity) / self.scale >= .05:
            value[2] = wrap(np.arctan2(velocity[1], velocity[0]) - self.heading_anchor)
            COUNTS["measured_course_observations"] += 1
        else:
            COUNTS["low_speed_chassis_observations"] += 1
        return value

    def scan(self):
        ranges = old_scan(self)
        body = old_state(self)[2]
        course = state(self)[2]
        offset = wrap(course - body) * len(ranges) / (2 * np.pi)
        query = np.arange(len(ranges)) + offset
        left = np.floor(query).astype(int) % len(ranges)
        right = (left + 1) % len(ranges)
        # The scan is an actor input, while the exact public map and occupancy
        # remain the verifier inputs. Neighbor minima avoid inventing range.
        return np.where(np.isclose(query - np.floor(query), 0., atol=1e-9),
                        ranges[left], np.minimum(ranges[left], ranges[right]))

    def encode(agent, value, control, scale,
               mapping="native_impulse_brake_feedforward"):
        adjusted = np.asarray(control, float).copy()
        rear = float(agent.REAR_WHEELBASE) / scale
        denominator = np.sqrt(max(.01, 1 - (rear * adjusted[1]) ** 2))
        adjusted[1] /= denominator
        return old_encode(agent, value, adjusted, scale, mapping)

    def course_prediction(value, control, dt, vmax, rear_length):
        return move(value, control, dt, vmax)

    cls.state, cls.scan = state, scan
    bridge_module.encode_control = encode
    bridge_module.com_prediction = course_prediction
    task_module.com_prediction = course_prediction
