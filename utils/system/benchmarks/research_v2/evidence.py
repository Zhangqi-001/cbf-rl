"""Independent replay of the queue, application poses and original margins."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.branch_recovery.dispatch_evidence import support_id
from src.branch_recovery.position_support import PositionSupport
from src.stage3b.numeric import roundoff_tolerance
from src.stage3c.safety import BackupFilter
from src.stage3d.occupancy import CachedOccupancy
from src.stage3e.execution import prediction


class RecordedPositionSupport(PositionSupport):
    def observe(self, origin, detection):
        self.reading = None if detection is None else np.asarray(detection).copy()
        return super().observe(origin, detection)


def close(state, expected, atol=1e-8):
    return np.allclose(state, expected, atol=atol, rtol=0.)


def successors_for(graph, cfg, edges, begin, end):
    period = cfg["target_period_steps"]
    for _ in range(end // period - begin // period):
        edges = graph.turn_successors(edges, np.deg2rad(cfg["target_max_turn_deg"]))
    return edges


class Recheck:
    """Use the original shield's geometry and occupancy envelope off the control path."""

    static_margin = BackupFilter.static_margin
    adjusted = BackupFilter.adjusted

    def __init__(self, env):
        self.graph, self.map, self.cfg = env.graph, env.map, env.cfg
        self.radius, self.stop_tick = env.safety.radius, env.safety.stop_tick
        self.occupancy = CachedOccupancy(self.graph, self.cfg)

    def view(self, edges, begin, end):
        return successors_for(self.graph, self.cfg, edges, begin, end)

    def check(self, state, previous, controls, tick, active):
        cfg = self.cfg
        controls = np.asarray(controls)
        limits = np.array([cfg["amin"], -cfg["kmax"]]), np.array([cfg["amax"], cfg["kmax"]])
        rates = cfg["dt"] * np.array([cfg["a_rate"], cfg["k_rate"]])
        changes = np.diff(np.vstack((previous, controls)), axis=0)
        assert np.all(controls >= limits[0] - 1e-8) and np.all(controls <= limits[1] + 1e-8)
        assert np.all(abs(changes) <= rates + 1e-8)
        poses = prediction(state, controls, cfg)
        # CachedOccupancy.update expects increasing clocks; clear only when seeking backwards.
        if self.occupancy.tick is not None and self.occupancy.tick > tick:
            self.occupancy = CachedOccupancy(self.graph, self.cfg)
        self.occupancy.update(SimpleNamespace(tick=tick, active=active))
        margins = self.adjusted(poses[:, None, :], tick)[:, 0, :]
        return dict(margin_m=float(margins.min()), static_margin_m=float(margins[:, 0].min()),
                    immediate_margin_m=float(margins[:9].min()),
                    checked_prefix_samples=int(np.count_nonzero(np.logical_and.accumulate(margins.min(axis=1) >= 0.))),
                    exact_rest=bool(len(poses) > self.stop_tick and (poses[self.stop_tick:, 3] == 0.).all()
                                    and controls[-1, 0] <= 0.)), poses


def copy_frame(env):
    """Copy the causal observation and already committed input before solving."""
    return dict(tick=env.tick, state=env.ego.copy(), previous=env.prev_u.copy(),
                committed=env.committed.copy(), active=env.belief.active.copy(), reading=env.belief.reading,
                token=env.history[-1].copy())


def collect(env, choose, *, capture_requests=False):
    """Run normally. Capture pre-solve observations separately from off-path verification."""
    frames, actions = [], []
    advance = env.advance

    def traced_advance():
        frames.append(copy_frame(env))
        return advance()

    done = False
    with patch.object(env, "advance", traced_advance):
        while not done:
            request_tick = env.tick
            action, service = choose(env.hist())
            _, _, done, info = env.rollout(action, service)
            if capture_requests:
                actions.append(dict(submitted_tick=request_tick, option=np.asarray(info["effective_option"]).copy(),
                                    elapsed_ticks=env.tick - request_tick, request_id=env.request_serial - 1))
    assert len(frames) == len(env.execution_trace)
    return frames, actions, info


def intervals(env, frames):
    """Return one replayed record per actual physical interval, including startup."""
    checker = Recheck(env)
    trace, cfg = env.execution_trace, env.cfg
    startup = env.startup_safety
    start = frames[0]
    records = []
    applied = {}
    if startup and startup["checked"]:
        controls = np.zeros((env.safety.steps, 2))
        checked, poses = checker.check(start["state"], start["previous"], controls, 0, start["active"])
        assert checked["exact_rest"] and checked["margin_m"] >= 0.
        assert abs(checked["margin_m"] - startup["margin_m"]) <= 1e-8
        applied[0] = dict(controls=controls, poses=poses, support=start["active"], full=True)
        boot = "startup_full"
    else:
        boot = "startup_unchecked"
    records.append(dict(application_tick=1, dispatch_tick=0, grade=boot, actual_input=trace[0]["executed"],
                        realized_state=trace[0]["state"], **(startup or {})))
    assert close(trace[0]["executed"], start["committed"])
    for i, (decision, following) in enumerate(zip(trace, trace[1:])):
        receipt = decision["dispatch_evidence"]
        tick, current = decision["tick"], frames[i]
        assert (current["tick"] + 1 == tick == frames[i + 1]["tick"] == following["tick"] - 1)
        assert close(current["committed"], decision["executed"])
        assert close(receipt["input"], following["executed"]) and close(receipt["input"], frames[i + 1]["committed"])
        assert decision["next_input_source"] == receipt["source"]
        chain = decision["admission_clock"]["chain_ms"]
        assert receipt["deadline_rejected"] == (chain > cfg["executor_budget_ms"])
        causal = checker.view(current["active"], current["tick"], tick)
        row = dict(application_tick=tick + 1, dispatch_tick=tick, source=receipt["source"],
                   actual_input=receipt["input"], chain_ms=chain, observed_edges=len(causal),
                   selection=receipt.get("selection"), check_origin_tick=receipt.get("origin_tick"))
        if receipt["source"] == "fresh_check":
            assert receipt["support_id"] == support_id(SimpleNamespace(active=causal))
            assert receipt["origin_tick"] == tick and close(decision["executed"], receipt["previous"])
            assert close(receipt["first"], following["executed"]) and close(receipt["controls"][0], receipt["first"])
            assert receipt["end_tick"] == tick + env.safety.steps
            tolerance = max(1e-8, float(roundoff_tolerance([receipt["previous"][1]])[0]))
            assert close(decision["state"], receipt["origin_state"], tolerance)
            checked, poses = checker.check(decision["state"], decision["executed"], receipt["controls"], tick, causal)
            full = (receipt["finite"] and receipt["exact_rest"] and receipt["margin_m"] >= 0.
                    and checked["exact_rest"] and checked["margin_m"] >= 0.)
            local = (checked["exact_rest"] and checked["static_margin_m"] >= -1e-6
                     and checked["immediate_margin_m"] >= 0.)
            grade = "fresh_invariant" if full and receipt["invariant"] else "fresh_finite" if full else (
                "local_prefix" if local else "best_effort")
            if full or local:
                applied[tick] = dict(controls=receipt["controls"], poses=poses, support=causal, full=full,
                                     prefix_samples=checked["checked_prefix_samples"])
            row.update(grade=grade, logged_margin_m=receipt["margin_m"], **checked)
        elif receipt["source"] in ("retained_check", "retained_local_prefix"):
            source_tick = receipt["origin_tick"]
            source = applied.get(source_tick)
            index = receipt["control_index"]
            valid = False
            if source is not None:
                older = checker.view(source["support"], source_tick, tick)
                assert 0 <= index < len(source["controls"]) and index == tick - source_tick
                valid = bool(close(source["poses"][index], decision["state"])
                             and close(source["controls"][index], receipt["input"])
                             and close(source["poses"][index + 1], following["state"])
                             and np.isin(causal, older).all())
            assert receipt["ready_ms"] <= cfg["executor_budget_ms"]
            if receipt["source"] == "retained_check":
                grade = "retained_full_prefix" if valid and source["full"] else "retained_without_replay_proof"
            else:
                proven = (valid and min(source["prefix_samples"], receipt["prefix_samples"]) - index >= 9)
                grade = "retained_local_prefix" if proven else "retained_without_replay_proof"
            row.update(grade=grade,
                       retained_index=index, retained_ready_ms=receipt["ready_ms"])
        else:
            assert close(decision["executed"], receipt["input"])
            row.update(grade="unchecked_hold", zero_speed_hold=bool(decision["state"][3] == 0.
                                                                     and np.all(receipt["input"] == 0.)))
        records.append(row)
    assert len(trace) == len(records)
    return records


COMPLETE_GRADES = frozenset(("startup_full", "fresh_invariant", "fresh_finite", "retained_full_prefix"))


def summary(env, info, records):
    counts = Counter(row["grade"] for row in records)
    strict = counts.keys() <= COMPLETE_GRADES
    timing = env.episode_chain
    return dict(goal=bool(info["goal"]), contact=bool(info["collision"]), timeout=bool(info["timeout"]),
                seconds=info["travel_time"], first_detection_tick=None if env.first_reveal is None else round(
                    env.first_reveal / env.cfg["dt"]), levels=dict(counts), intervals=len(records),
                strict_completed=bool(info["goal"] and strict), unproven_intervals=sum(
                    v for k, v in counts.items() if k not in COMPLETE_GRADES),
                executor_misses=env.executor_misses, late_acceptance=0,
                chain_p95_ms=float(np.percentile(timing, 95)), chain_p99_ms=float(np.percentile(timing, 99)))
