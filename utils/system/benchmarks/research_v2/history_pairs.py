"""Measure whether identical current sensor frames require different braking tails."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.branch_recovery.common import config, read, save, sha
from src.branch_recovery.env import RecoveryLearningEnv
from src.stage3e.execution import propagated
from src.unstructured_v1.geometry import move

from .evidence import RecordedPositionSupport, Recheck
from .scenes import ARTIFACTS, CONFIG, case, installed, load_split
from .validate import drive, readings, target_at


def replay_pair(env, row, split, cfg, spec):
    scripts = [split.schedules[seed] for seed in row["dynamic_seeds"]]
    period = cfg["target_period_steps"]
    alias = scripts[2]["alias_period"] * period
    assert alias == scripts[3]["alias_period"] * period
    # One predeclared branch-independent action sequence reaches the upstream
    # waiting position. The offline comparison samples the alias along it.
    state, controls = drive(row, cfg, spec, wait_until=cfg["max_steps"])
    target = np.stack([target_at(script, np.arange(alias + 1), period) for script in scripts], axis=1)
    sensor = readings(state[:alias + 1], target, env.map, cfg["sensor_range"])
    scope = sensor[max(0, alias - spec["observation_probe_history"] + 1):alias + 1]
    raw_current = scope[-1][2]
    result = dict(layout=row["id"], topology=row["family"], tick=alias, buffer_m=spec["physical_probe_hold_buffer_m"],
                  pose=state[alias], applied_input=controls[alias], same_frame=False)
    if raw_current is None or raw_current != scope[-1][3] or all(raw[2] == raw[3] for raw in scope):
        return result
    prior = env.belief.active.copy()
    views = []
    for branch in (2, 3):
        belief = RecordedPositionSupport(env.graph, prior, env.cfg, "naive")
        for tick, frame in enumerate(sensor):
            belief.transition(tick)
            measurement = None if frame[branch] is None else np.asarray(frame[branch])
            belief.observe(state[tick, :2], measurement)
            assert belief.covers(target[tick, branch])
        views.append(propagated(belief, alias + 1))
    origin = move(state[alias], controls[alias], cfg["dt"], cfg["vmax"])
    safety = env.safety
    pack = safety.prepare_view(origin, controls[alias], views[0], env.map)
    horizon, bank = pack["path"], pack["controls"]
    rest = (horizon[safety.stop_tick:, :, 3] == 0.).all(axis=0) & (bank[-1, :, 0] <= 0.)
    margins, valid = [], []
    for belief in views:
        checker = Recheck(env)
        checker.occupancy.update(belief)
        score = checker.adjusted(horizon, alias + 1).min(axis=(0, 2))
        margins.append(score)
        valid.append(rest & (score >= 0.))
    difference = valid[0] ^ valid[1]
    left, right = (int(np.count_nonzero(v & difference)) for v in valid)
    movement = difference & pack["moving"]
    representatives = np.flatnonzero(difference)
    if len(representatives):
        representatives = representatives[np.argsort(-abs(margins[0][representatives] - margins[1][representatives]))[:8]]
    return dict(result, same_frame=True, reading=raw_current, application_tick=alias + 2,
                short_readings=[r[2] for r in scope], long_readings=[r[3] for r in scope],
                application_pose=origin, active_short=views[0].active, active_long=views[1].active,
                candidates=len(rest), full_short=int(valid[0].sum()), full_long=int(valid[1].sum()),
                short_only=left, long_only=right, different_moving_tails=int(movement.sum()),
                max_margin_difference_m=float(abs(margins[0] - margins[1]).max()),
                examples=[dict(first=bank[0, i], stopped_at=horizon[-1, i], short_m=margins[0][i],
                               long_m=margins[1][i], moving=bool(pack["moving"][i])) for i in representatives])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=ARTIFACTS)
    parser.add_argument("--buffers", type=float, nargs="+", default=[2.6, 3.8, 4.6, 5.4])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path.")
    cfg, spec = config(), read(CONFIG)
    train = load_split("train", args.data)
    records = []
    with (installed(train), patch("src.stage3a.env.HiddenOccupancy", RecordedPositionSupport)):
        env = RecoveryLearningEnv(dict(cfg, _scene_initialized=True), split="validation")
        for row in train.layouts:
            if row["family_index"] not in spec["online_sample_train_indices"]:
                continue
            for buffer in args.buffers:
                env.reset(options=case(row, 2, 100))
                records.append(replay_pair(env, row, train, cfg, dict(spec, physical_probe_hold_buffer_m=buffer)))
    save(args.output, dict(train_manifest_sha256=sha(args.data / "train.json"),
                           source_sha256=sha(Path(__file__)), records=records))
    print("Sampled", len(records), "identical frame", sum(r["same_frame"] for r in records),
          "different moving tails", sum(r.get("different_moving_tails", 0) > 0 for r in records), flush=True)


if __name__ == "__main__":
    main()
