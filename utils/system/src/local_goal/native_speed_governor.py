"""Mirror the original plant's speed saturation in native action encoding."""

from collections import Counter

import numpy as np


COUNTS = Counter()
RECORDS = []


def install(vmax, dt):
    from . import metadrive_physical_bridge as bridge
    original = bridge.encode_control

    def encode(agent, state, control, scale,
               mapping="native_impulse_brake_feedforward"):
        requested = np.asarray(control, float)
        effective = requested.copy()
        target_speed = np.clip(float(state[3]) + requested[0] * dt, 0., vmax)
        # The toy plant saturates velocity during integration. Native Bullet
        # only sees wheel forces, so cap the force request at the same speed
        # boundary instead of repeatedly applying positive hold acceleration.
        effective[0] = min(effective[0], (target_speed - float(state[3])) / dt)
        changed = bool(abs(effective[0] - requested[0]) > 1e-9)
        COUNTS["native_action_encodings"] += 1
        COUNTS["speed_saturation_encodings"] += int(changed)
        answer = original(agent, state, effective, scale, mapping)
        RECORDS.append(dict(
            normalized_speed=float(state[3]), vmax=float(vmax),
            requested_acceleration=float(requested[0]),
            encoded_acceleration=float(effective[0]),
            native_action=answer.tolist(), speed_saturation=changed))
        return answer

    bridge.encode_control = encode
