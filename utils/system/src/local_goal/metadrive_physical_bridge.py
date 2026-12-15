"""Native vehicle units and odometry for the contract-controller interface.

This adapter owns no command queue, hidden-object state or safety certificate.
Its consumer must keep the controller's application and recheck protocol.
"""

import time

import numpy as np

from src.unstructured_v1.geometry import move, wrap


def encode_control(agent, state, control, scale, mapping="native_impulse_brake_feedforward"):
    control = np.asarray(control, float)
    wheelbase = (float(agent.LENGTH) * .6 if mapping == "existing_speed_bridge"
                 else float(agent.FRONT_WHEELBASE + agent.REAR_WHEELBASE))
    steering = np.arctan(wheelbase * control[1] / scale) / np.deg2rad(agent.max_steering)
    if mapping == "existing_speed_bridge":
        desired_speed = np.clip(state[3] + control[0] / 1.8, 0., 2.) * scale
        throttle = .35 * (desired_speed - state[3] * scale)
    else:
        assert mapping in ("native_force_feedforward",
                           "native_impulse_brake_feedforward"), mapping
        throttle = control[0] * scale * agent.MASS / (
            4 * agent.config["max_engine_force"])
        if control[0] < 0 and mapping == "native_impulse_brake_feedforward":
            # Bullet's wheel brake acts per physics step. Using engine-force
            # gain for braking was the large longitudinal bridge error.
            throttle = control[0] * scale * agent.MASS * .02 / (
                4 * agent.config["max_brake_force"])
    return np.clip([steering, throttle], -1., 1.)


def com_prediction(state, control, dt, vmax, rear_length):
    """Constant-steering bicycle prediction at the chassis reference point."""
    beta = np.arctan(rear_length * control[1])
    shifted = np.asarray(state, float).copy()
    shifted[2] = wrap(shifted[2] + beta)
    answer = move(shifted, [control[0], np.cos(beta) * control[1]], dt, vmax)
    answer[2] = wrap(answer[2] - beta)
    return answer


class NativePhysicalBridge:
    def __init__(self, native_env, local_start, cfg):
        self.native_env, self.cfg = native_env, cfg
        agent = native_env.agent
        self.scale = float(agent.LENGTH) / cfg["vehicle_length"]
        start = np.asarray(local_start, float)
        self.heading_anchor = float(agent.heading_theta) - start[2]
        c, s = np.cos(self.heading_anchor), np.sin(self.heading_anchor)
        self.rotation = np.array([[c, -s], [s, c]])
        self.origin = np.asarray(agent.position) - self.rotation @ start[:2] * self.scale
        native_dt = (native_env.config["decision_repeat"]
                     * native_env.config["physics_world_step_size"])
        assert abs(native_dt - cfg["dt"]) < 1e-9
        assert abs(native_env.config["physics_world_step_size"] - .02) < 1e-9

    def to_native(self, points):
        return np.asarray(points) @ self.rotation.T * self.scale + self.origin

    def to_local(self, points):
        return (np.asarray(points) - self.origin) @ self.rotation / self.scale

    def state(self):
        agent = self.native_env.agent
        return np.r_[self.to_local(agent.position),
            wrap(float(agent.heading_theta) - self.heading_anchor),
            float(agent.speed_km_h) / (3.6 * self.scale)]

    def scan(self):
        sensor = self.native_env.engine.get_sensor("lidar")
        cloud, _ = sensor.perceive(
            self.native_env.agent,
            self.native_env.engine.physics_world.dynamic_world,
            self.cfg["scan_count"], self.cfg["sensor_range"] * self.scale)
        # The native array starts forward; the controller starts at -pi.
        scan = np.roll(np.asarray(cloud), self.cfg["scan_count"] // 2)
        assert scan.shape == (self.cfg["scan_count"],) and np.isfinite(scan).all()
        return scan * self.cfg["sensor_range"]

    def step(self, control):
        control = np.asarray(control, float)
        before = self.state()
        began = time.perf_counter()
        native_action = encode_control(
            self.native_env.agent, before, control, self.scale)
        encoding_ms = 1000 * (time.perf_counter() - began)
        _, reward, terminated, truncated, info = self.native_env.step(native_action.tolist())
        after = self.state()
        nominal = move(before, control, self.cfg["dt"], self.cfg["vmax"])
        adapted = com_prediction(before, control, self.cfg["dt"], self.cfg["vmax"],
            float(self.native_env.agent.REAR_WHEELBASE) / self.scale)
        nominal_error, adapted_error = after - nominal, after - adapted
        nominal_error[2], adapted_error[2] = wrap(nominal_error[2]), wrap(adapted_error[2])
        assert np.isfinite(np.r_[before, after, native_action, reward]).all()
        return dict(state_before=before.tolist(), state_after=after.tolist(),
            requested_physical=control.tolist(), applied_native=native_action.tolist(),
            nominal_prediction=nominal.tolist(), native_model_prediction=adapted.tolist(),
            nominal_error=nominal_error.tolist(), native_model_error=adapted_error.tolist(),
            original_queue_state_compatible=bool(abs(nominal_error).max()
                <= self.cfg["stage3e_state_tolerance"]),
            geometric_contact=bool(info.get("crash", False)),
            out_of_road=bool(info.get("out_of_road", False)),
            terminated=bool(terminated), truncated=bool(truncated),
            action_encoding_ms=encoding_ms,
            native_step_ms=1000 * (time.perf_counter() - began),
            original_contract_executor_connected=False,
            persistent_certificate_claimed=False)
