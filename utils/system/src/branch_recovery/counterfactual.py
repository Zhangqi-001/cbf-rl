"""Training-only rollouts from one legal decision state and committed queue."""

from copy import deepcopy

import numpy as np

from .grounded_env import ANCHOR


def first_physical_difference(a, b):
    for index, (one, two) in enumerate(zip(a, b)):
        if np.max(np.abs(one[0] - two[0])) > 1.e-6:
            return index
    return None


def verified_authority(a, b):
    first = first_physical_difference(a, b)
    return (first is not None and a[first][1] and b[first][1]
            and not any(one[2] != two[2] for one, two in zip(a[:first], b[:first])))


def fork_episode(env):
    """Copy episode state while reusing read-only scene, route and query data."""
    safety = env.safety
    occupancy = safety.occupancy
    shared = [env.cfg, env.graph, env.map, env.navigator, env.reference,
              safety.lookout, *safety.lookout_routes.values()]
    for owner, names in ((safety, ("trees", "forecast_cache")),
                         (safety.proposal, ("trees",)),
                         (occupancy, ("relative_trees",))):
        for name in names:
            shared.extend(getattr(owner, name, {}).values())
    if occupancy is not None:
        shared.extend(tree for tree, _ in occupancy.terminal_trees.values())
    memo = {id(value): value for value in shared if value is not None}
    # Keep live packets via their pending/queued/active references. The fork
    # does not need any historical telemetry, which grows with the episode.
    for name in ("requests", "request_service", "applied_delays", "episode_chain",
                 "episode_filter", "observations_ms", "tokens_ms", "control_ms",
                 "trace", "execution_trace"):
        value = getattr(env, name)
        if value is not None:
            memo[id(value)] = []
    return deepcopy(env, memo)


def paired_options(snapshot, action, service_ms, rng):
    """Replay anchor and exploratory options at a common alternate transport delay.

    The contrast uses the same exogenous target RNG, original observation
    history and absolute arrival times of packets already in flight. The TD
    continuation assumes the new transport profile holds for future requests.
    """
    cfg = snapshot.cfg
    original = snapshot.transport_ms
    levels = np.asarray(cfg["delay_levels_ms"])
    nearest = np.argmin(np.abs(levels - original))
    delay = float(rng.choice(np.delete(levels, nearest)))
    maneuver = action
    if action[0] == 0:
        # An on-policy anchor still supplies an action contrast. Other modes
        # remain subject to the same rate limits and application-state checks.
        maneuver = np.array([rng.integers(1, cfg["modes"]),
                             *rng.uniform(-1., 1., size=2), -.9], np.float32)
    verify = cfg.get("counterfactual_requires_authority", False)

    def run(trial, option):
        trial.transport_ms = delay
        next_history, reward, done, info = trial.rollout(option, service_ms, capture_physics=verify)
        return (next_history, info["effective_option"], reward, done,
                info["goal"], info["duration"], info["branch"],
                delay / cfg["max_delay_ms"], info["mobility_cost"],
                info["request_applied"]), info.get("option_execution")

    if not verify:
        alternatives = snapshot, fork_episode(snapshot)
        return [run(trial, option)[0] for trial, option in
                zip(alternatives, (ANCHOR, maneuver), strict=True)]

    baseline, a = run(fork_episode(snapshot), ANCHOR)
    alternate, b = run(fork_episode(snapshot), maneuver)
    if not verified_authority(a, b):
        return []
    repeated, c = run(snapshot, ANCHOR)
    if (len(a) != len(c) or first_physical_difference(a, c) is not None
            or any(one[1:] != two[1:] for one, two in zip(a, c))
            or baseline[3:5] != repeated[3:5]):
        return []
    return [baseline, alternate]
