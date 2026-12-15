"""Regression checks for finite reward and lawful fixed-boundary execution."""

import numpy as np

from .common import config, setup
from .train import Replay


def check_replay(cfg):
    replay = Replay(dict(cfg, replay_capacity=3))
    h = np.zeros((cfg["history"], cfg["token_dim"]), np.float32)

    def add(episode, mode=0, branch=3, done=False, goal=False):
        return replay.add((h, h, [mode, 0., 0., -.9], 0., .99, done, goal,
                           branch, .8, [0., 0., 0.]), episode)

    old = add(10)
    other = add(11)
    add(12)
    last = add(10, done=True, goal=True)
    try:
        replay.finish([other, last], True, 10)
    except ValueError:
        pass
    else:
        raise AssertionError("one worker relabeled a different worker's transition")
    replay.finish([old, last], True, 10)
    np.testing.assert_array_equal(replay.arrays[-1], [1., -1., -1.])
    for args in (dict(mode=-1), dict(mode=.5), dict(branch=4), dict(goal=True)):
        try:
            add(13, **args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid replay labels: {args}")


def main():
    setup()
    from .env import RecoveryLearningEnv

    cfg = config()
    check_replay(cfg)
    env = RecoveryLearningEnv(cfg)
    env.plain = True
    state = np.array([13.433459622746852, 1.1616518727874308, -0.13892443343413774, .95])
    env.reset(options=dict(case_seed=48000515, branch=3, delay_ms=100))
    env.ego = state.copy()
    assert np.isfinite(env.navigator.distance(state[:2])[0])
    _, reward, _, _ = env.advance()
    assert not np.isfinite(env.navigator.distance(env.ego[:2])[0])
    assert np.isfinite(reward), reward
    print(f"finite-to-unreachable reward: {reward:.6f}")

    env.reset(options=dict(case_seed=48000143, branch=3, delay_ms=100))
    env.ego = np.array([2.040499999878418, 7.894766643516381,
                        .00013420901470295732, .33])
    assert np.isposinf(env.navigator.distance(env.ego[:2])[0])
    env.tick = cfg["max_steps"] - 1
    _, reward, done, info = env.advance()
    assert np.isposinf(env.navigator.distance(env.ego[:2])[0])
    assert np.isfinite(reward) and done and info["timeout"] and not info["goal"]
    print(f"unreachable-to-unreachable reward: {reward:.6f}, terminal timeout")

    for delay in cfg["delay_levels_ms"]:
        h, _ = env.reset(options=dict(case_seed=48000003, branch=3, delay_ms=delay))
        option = np.array([0., .35, .1, -.8])
        actual = []
        for _ in range(8):
            old = env.committed.copy()
            h, _, done, info = env.rollout(option, 1.)
            np.testing.assert_allclose(info["executed_action"], old, atol=1e-10)
            np.testing.assert_array_less(np.abs(env.committed - old), 1e-8 +
                                          cfg["dt"] * np.array([cfg["a_rate"], cfg["k_rate"]]))
            assert not done and info["truth_covered"] and np.isfinite(h).all()
            actual += env.applied_delays[len(actual):]
        assert actual and min(actual) >= delay + 1., (delay, actual)
        assert all(p["arrival_ms"] == p["input_ms"] + p["service_ms"] + delay
                   for p in env.requests)
        assert sum(env.outcome(info)["request_dispositions"].values()) == 8
        print(f"{delay:3d} ms transport: {min(actual):.0f} ms first possible application")

    env.reset(options=dict(case_seed=48000003, branch=3, delay_ms=250))
    env.rollout(option, 1.)
    old = env.pending_requests[0]
    committed = env.committed.copy()
    env.update["first_detection"] = True
    _, _, _, info = env.rollout(option, 1.)
    assert old["status"] == "invalidated_on_reveal"
    np.testing.assert_array_equal(info["executed_action"], committed)
    assert env.requests[-1]["status"] == "pending"
    print("reveal cancels a pending request and preserves the committed input")


if __name__ == "__main__":
    main()
