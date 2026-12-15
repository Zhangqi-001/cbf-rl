"""Physical counterfactuals. Prescribed inputs are witnesses, not shield approvals."""
from concurrent.futures import ProcessPoolExecutor
import hashlib

import numpy as np

from benchmarks.paired_occlusion.evaluate import OUT
from benchmarks.paired_occlusion.scenes import BRANCHES, ROOT, case, installed
from src.branch_recovery.common import config, read, save
from src.branch_recovery.env import RecoveryLearningEnv
from src.unstructured_v1.env import OcclusionEnv
from src.unstructured_v1.belief import HiddenOccupancy


DECISION = 48
WAIT_TICKS = 58


def yield_from_detection(state, belief):
    if not belief.last_update["detection"]:
        return False
    support = belief.future(0.) - state[:2]
    # All witness approaches have zero yaw. Use the car's own frame.
    lateral = support @ np.array([-np.sin(state[2]), np.cos(state[2])])
    forward = support @ np.array([np.cos(state[2]), np.sin(state[2])])
    return bool(np.any((forward > 0) & (forward < 6) & (abs(lateral) < 1.85)))


def probe(env, row, branch, wait):
    _, _ = env.reset(options=case(row, branch, 100))
    previous = np.zeros(2)
    sightings, obs_hash, passive, decision, xdecision = [], [], None, None, None
    start = env.ego.copy()
    stationary = HiddenOccupancy(env.graph, env.belief.active.copy(), env.cfg, "naive")
    passive_hash = []
    initial_support = len(env.belief.active)
    assert initial_support and not env.belief.last_update["detection"]
    while True:
        tick = env.tick
        if tick <= DECISION:
            obs_hash.append(hashlib.sha256(env.base_observation.tobytes()+
                            env.belief.active.tobytes()).hexdigest()[:24])
        if env.belief.last_update["detection"]:
            sightings.append(tick)
        visible = env.hidden_exists and env.map.visible(start[:2], [env.target], env.cfg["sensor_range"])[0]
        if tick <= DECISION:
            stationary.transition(tick)
            stationary.observe(start[:2], env.target if visible else None)
            sensor = env.target.tobytes() if visible else b""
            passive_hash.append(hashlib.sha256(sensor+stationary.active.tobytes()).hexdigest()[:24])
        if passive is None and visible:
            passive = tick
        if tick == DECISION:
            decision = yield_from_detection(env.ego, env.belief)
            xdecision = env.ego.tolist()
        speed = 0. if wait and DECISION <= tick < DECISION+WAIT_TICKS else 1.35
        target = np.clip(2*(speed-env.ego[3]), env.cfg["amin"], env.cfg["amax"])
        u = np.array([np.clip(target, previous[0]-.6, previous[0]+.6), 0.])
        if tick == 0:
            u[:] = 0.
        previous = u
        env.safety.solve = lambda *_: (u, dict(backup_used=False, backup_failure=False, intervention=0.))
        _, _, term, trunc, info = OcclusionEnv.step(env, np.zeros(2))
        if term or trunc:
            break
    return dict(goal=info["goal"], contact=info["collision"], time_s=info["travel_time"],
                gap_m=info["minimum_dynamic_gap"] if branch else None,
                seen_tick=sightings[0] if sightings else None, stationary_seen_tick=passive,
                stationary_observed_through=env.tick-1, legal_yield=decision, decision_state=xdecision,
                prefix_hash=obs_hash, passive_prefix=passive_hash, initial_support=initial_support)


def run(ident):
    with installed() as registry:
        row = registry[ident]
        env = RecoveryLearningEnv(dict(config(), _scene_initialized=True), split="validation")
        result = {}
        for b, name in enumerate(BRANCHES):
            go, wait = (probe(env, row, b, hold) for hold in (False, True))
            assert go["prefix_hash"] == wait.pop("prefix_hash")
            assert go["passive_prefix"] == wait.pop("passive_prefix")
            result[name] = dict(go=go, wait=wait)
        for a, b in (("absent", "depart"), ("depart", "return"), ("absent", "return")):
            left, right = result[a]["go"], result[b]["go"]
            first = next((i for i, (l, r) in enumerate(zip(left["prefix_hash"],right["prefix_hash"]))
                          if l != r), None)
            seen = [t for t in (left["seen_tick"], right["seen_tick"]) if t is not None]
            assert first is None or (seen and first >= min(seen))
            result.setdefault("first_legal_difference", {})[a+"_"+b] = first
            result.setdefault("first_stationary_difference", {})[a+"_"+b] = next(
                (i for i, (l,r) in enumerate(zip(left["passive_prefix"],right["passive_prefix"]))
                 if l != r), None)
        return dict(layout=ident, family=row["family"], **result)


if __name__ == "__main__":
    ids = [r["id"] for r in read(ROOT/"layouts.json")["layouts"]]
    with ProcessPoolExecutor(4) as pool:
        save(OUT/"physical_probes.json", list(pool.map(run, ids)))
