"""Cross future target randomness and new-request delays at development snapshots.

Current hidden state is retained by the offline evaluator. The controller sees
only the unchanged 96 lawful features. Existing commitments are never retimed.
"""
import argparse
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .branches import Controller, clone, maneuver_library, outcome
from .common import CONFIG, csv_write, features, load_base, read, save, setup, sha
from .env import LocalEnv
from src.stage4b.evaluate import script_for


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'),
        default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item()).encode()
    return hashlib.sha256(encoded).hexdigest()


class RecordingController(Controller):
    def __init__(self, model):
        super().__init__(model)
        self.first_features = None

    def __call__(self, packet, planner):
        action = super().__call__(packet, planner)
        if self.first_features is None:
            self.first_features = self.x.copy()
        return action


class RecordingEnv(LocalEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.factorial_trace = []

    def transition(self, request=None):
        result = super().transition(request)
        row = self.last_record
        self.factorial_trace.append(dict(tick=self.tick - 1,
            state=row['state'], state_after=row['state_after'], control=row['physical_input'],
            target_after_evaluator=self.target.tolist() if self.hidden_exists else None,
            truth_edge_evaluator=int(self.truth_edge), detected_ever=row['detected_ever'],
            active_support_edges=len(row['active_support_edges']),
            selected_finite=row['timing']['selected_finite'],
            selected_immediate=row['timing']['selected_immediate'],
            continuation_scope=row['timing']['continuation_scope'],
            planner_launched=row['timing']['planner_launched'],
            planner_accepted=row['timing']['planner_accepted'],
            scheduled_meta=row['timing'].get('scheduled_meta'),
            collision=row['collision'], success=row['success'], timeout=row['timeout']))
        return result


def commitment(env):
    return digest(dict(ego=env.ego, current=env.current, scheduled=env.scheduled,
        pending=env.pending, busy_until=env.planner_busy_until, target=env.target,
        truth_edge=env.truth_edge, observation=env.observe_cached,
        active=env.belief.active, detected=env.belief.detected_ever,
        last_timing={k: v for k, v in env.last_timing.items()
            if 'measured' not in k and k not in ['feedback_compute_ms']}))


def future_script(original, alternate, tick, max_steps, alternate_future):
    # Only service times for planner requests launched after the snapshot vary.
    # Observation, executor and recheck clocks remain the original sequence.
    planner_keys = ['planner_ms', 'planner_compute_ms', 'ipc_ms', 'policy_ms']
    original_ticks, alternate_ticks = original['ticks'], alternate['ticks']
    ticks = []
    for i in range(max_steps + 1):
        entry = copy.deepcopy(original_ticks[i % len(original_ticks)])
        if alternate_future and i > tick:
            replacement = alternate_ticks[i % len(alternate_ticks)]
            for key in planner_keys:
                entry[key] = replacement[key]
        ticks.append(entry)
    result = dict(original)
    result['ticks'] = ticks
    return result


def run(definition, folder):
    setup(False)
    import torch
    import psutil
    torch.set_num_threads(1)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    psutil.Process().cpu_affinity(definition['cpu_affinity'])
    from .exact_cache import install, uninstall
    install()
    cfg, model = read(CONFIG), load_base()
    library = maneuver_library()
    all_rows, snapshots, sources = [], [], {str(CONFIG): sha(CONFIG)}
    began = time.perf_counter()
    try:
        for case in definition['cases']:
            original, original_path = script_for(cfg, case, 'trace_frozen')
            alternate, alternate_path = script_for(cfg, case, 'trace_intervention')
            sources[str(original_path)] = sha(original_path)
            sources[str(alternate_path)] = sha(alternate_path)
            control = RecordingController(model)
            env = RecordingEnv(cfg, 'frozen_sac', control, script=original)
            control.env = env
            env.reset(options={'case_seed': case['seed']})
            pending_probes = list(definition['probe_ticks'])
            try:
                while pending_probes:
                    tick = env.tick
                    planned = pending_probes[0]
                    snapshot = clone(env, control) if planned <= tick <= planned + 4 else None
                    _, _, term, trunc, info = env.transition()
                    if snapshot is not None and info['timing']['planner_launched']:
                        pending_probes.pop(0)
                        identifier = f'{case["id"]}_tick{tick:03d}'
                        identity = commitment(snapshot)
                        prefix_sha = digest(snapshot.factorial_trace)
                        legal = control.x.copy()
                        target_seed = definition['future_rng_seed'] + 17 * case['seed'] + tick
                        meta = dict(id=identifier, case=case, tick=tick,
                            planned_tick=planned, commitment_sha256=identity,
                            history_sha256=prefix_sha, feature_sha256=hashlib.sha256(legal.tobytes()).hexdigest(),
                            features=legal.tolist(), target_evaluator=snapshot.target.tolist(),
                            truth_edge_evaluator=int(snapshot.truth_edge),
                            detected_ever=bool(snapshot.belief.detected_ever),
                            pending_present=snapshot.pending is not None,
                            future_target_seed=target_seed,
                            baseline_rng_state=snapshot.truth_rng.bit_generator.state,
                            original_clock=str(original_path), alternate_clock=str(alternate_path))
                        snapshots.append(meta)
                        save(folder / 'snapshots' / f'{identifier}.json', meta)
                        for candidate in definition['candidates']:
                            for target_future in [0, 1]:
                                for delay_future in [0, 1]:
                                    b = clone(snapshot, snapshot.callback)
                                    b.callback.env = b
                                    b.callback.first_features = None
                                    b.factorial_trace = []
                                    assert b.planner.owner is b and b.planner.callback is b.callback
                                    assert commitment(b) == identity
                                    if target_future:
                                        b.truth_rng = np.random.default_rng(target_seed)
                                    b.delay_script = future_script(original, alternate, tick,
                                        cfg['max_steps'], delay_future)
                                    assert commitment(b) == identity
                                    result = outcome(b, b.callback, tick, library[candidate], audit_contact=True)
                                    # Same decision information for every action and future cell.
                                    assert np.array_equal(b.callback.first_features, legal), identifier
                                    if candidate == 0:
                                        assert np.allclose(result['first_input'], env.last_record['physical_input'],
                                            rtol=0, atol=1e-10)
                                        assert np.allclose(result['first_state_after'], env.ego,
                                            rtol=0, atol=1e-10)
                                    name = f'{identifier}_a{candidate}_r{target_future}_d{delay_future}'
                                    trace_path = folder / 'traces' / f'{name}.jsonl.gz'
                                    trace_path.parent.mkdir(exist_ok=True)
                                    with gzip.open(trace_path, 'wt', encoding='utf-8') as stream:
                                        for row in b.factorial_trace:
                                            stream.write(json.dumps(row, separators=(',', ':'),
                                                default=lambda v: v.tolist() if isinstance(
                                                    v, np.ndarray) else v.item()) + '\n')
                                    result.update(snapshot_id=identifier, candidate=candidate,
                                        descriptor=list(library[candidate]), target_future=target_future,
                                        delay_future=delay_future, trace=trace_path.as_posix(),
                                        trace_sha256=sha(trace_path), same_initial_legal_input=True,
                                        same_initial_commitments=True, history_sha256=prefix_sha)
                                    save(folder / 'rows' / f'{name}.json', result)
                                    all_rows.append(result)
                                    b.close()
                                    save(folder / 'status.json', dict(status='running',
                                        completed=len(all_rows), expected=definition['expected_branches'],
                                        snapshot=identifier, physical_steps=sum(r['physical_steps'] for r in all_rows)))
                                    print(dict(completed=len(all_rows), snapshot=identifier,
                                        candidate=candidate, target_future=target_future,
                                        delay_future=delay_future, success=result['success'],
                                        geometric_contact=result['geometric_contact']), flush=True)
                    if tick > planned + 4 and pending_probes and pending_probes[0] == planned:
                        raise RuntimeError(f'No planner launch for declared probe: {case["id"]}/{planned}')
                    if term or trunc:
                        assert not pending_probes, (case, pending_probes)
                        break
            finally:
                env.close()
    finally:
        uninstall()
    assert len(all_rows) == definition['expected_branches']
    csv_write(folder / 'summary.csv', all_rows)
    save(folder / 'receipt.json', dict(complete=True, snapshots=len(snapshots),
        branches=len(all_rows), physical_steps=sum(r['physical_steps'] for r in all_rows),
        wall_s=time.perf_counter()-began, sources=sources, source_sha256=sha(__file__),
        definition_sha256=sha(folder/'definition.json'), independent_test_loaded=False,
        model_updates=0, training_steps=0, frozen_evaluation_grid_modified=False,
        initial_legal_inputs_equal=True, initial_commitments_equal=True,
        scope='two future target RNG streams crossed with two future new-planner-request service clocks; development only'))
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--definition', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    definition = read(args.definition)
    assert definition['independent_test_used'] is False
    assert definition['expected_branches'] == len(definition['cases']) * len(
        definition['probe_ticks']) * len(definition['candidates']) * 4
    assert definition['candidates'] == [0, 6, 7, 8, 9, 10]
    assert all(c['layout'] in [511, 620] for c in definition['cases'])
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.definition, args.output / 'definition.json')
    shutil.copy2(__file__, args.output / 'source.py')
    save(args.output / 'status.json', dict(status='starting', completed=0,
        expected=definition['expected_branches'], started_at=datetime.now(timezone.utc).isoformat()))
    run(definition, args.output)


if __name__ == '__main__':
    main()
