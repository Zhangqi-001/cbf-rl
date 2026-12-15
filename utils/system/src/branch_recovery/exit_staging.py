"""Choose the approach while alternative stopping poses are still reachable."""

import numpy as np

from .event_approach import EARLY_MODE


def staged_rollout(experiment, env, history, original, settings):
    """Submit the existing low-pace feedback through the same request queue."""
    history, done, info = experiment.entry(env, history)
    if done:
        return info
    shield = env.safety
    if shield.island is None or not experiment.early_ready(env):
        return original(env, history, "v13", 0)
    geometry = shield.island
    state = env.ego
    lead_m = geometry.entry - state[:2] @ geometry.direction
    event = dict(status="staging_decision", tick=env.tick, application_state=state.copy(),
                 entry_lead_m=float(lead_m), new_request=True)
    shield.exit_events.append(event)
    history, done, info, _ = experiment.observe_motion(env, history, 1)
    if done:
        return info
    return experiment.continuation(env, history, 0)


def staging_option(settings):
    speed_fraction = settings.get("staging_speed_fraction", .88)
    if not .28 <= speed_fraction <= .88:
        raise ValueError("Staging speed is outside the existing approach option range.")
    return np.array([[EARLY_MODE, (speed_fraction - .58) / .30, 0., -.9]], dtype=np.float32)
