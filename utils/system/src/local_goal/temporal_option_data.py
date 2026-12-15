"""Multi-future paired labels at reference and forecast-controller states."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .common import read, save, sha, setup, load_base, csv_write
from .route_options import OptionEnv, clone
from .route_option_data import continuation
from .temporal_options import TemporalController, commitment, save_snapshot, load_snapshot, digest
from src.stage4b.evaluate import script_for


def write_trace(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'),
                default=lambda z: z.tolist() if isinstance(z, np.ndarray) else z.item())+'\n')


def case_data(case, behavior, output, definition):
    setup()
    import torch
    torch.set_num_threads(1)
    from .exact_cache import install
    install()
    cfg = read(definition['base_config'])
    base = load_base()
    control = TemporalController(base, definition, behavior)
    script, clock_path = script_for(cfg, case, case['data_profile'])
    env = OptionEnv(cfg, 'frozen_sac', control, script=script)
    control.env = env
    initial, _ = env.reset(options={'case_seed': case['seed'], 'dynamic_seed': case['dynamic_seed']})
    out = Path(output)
    targets = [t for t in definition['probe_ticks'] if t != 0 or behavior == 'base_sac']
    states, branches, reference_steps, branch_steps, reused_futures = 0, 0, 0, 0, 0
    noop_error = prefix_error = snapshot_error = 0.
    reference, noops = [], []
    started = time.perf_counter()
    while True:
        tick = env.tick
        probe = targets[0] if targets else None
        snapshot = clone(env) if probe is not None and probe <= tick <= probe+definition['probe_slack'] else None
        _, _, done, timeout, info = env.transition()
        reference.append(env.last_record)
        reference_steps += 1
        if snapshot is not None and info['timing']['planner_launched']:
            targets.pop(0)
            identity = commitment(snapshot)
            identifier = f'{case["id"]}_{behavior}_{tick}'
            snapshot_path = out/'snapshots'/f'{identifier}.pkl.gz'
            save_snapshot(snapshot_path, snapshot)
            if states == 0:
                restored = load_snapshot(snapshot_path, base)
                assert commitment(restored) == identity
                _, _, _, _, _ = restored.transition()
                snapshot_error = float(np.max(abs(restored.ego-env.ego)))
                assert snapshot_error < 1e-10
                restored.close()
            futures = []
            legal = None
            first_two_reference = None
            count = definition['futures'] if snapshot.hidden_exists else 1
            for future_id in range(count):
                group = []
                seed = definition['future_seed']+case['seed']*101+tick*7+future_id
                for option in range(3):
                    b = clone(snapshot)
                    assert commitment(b) == identity
                    if future_id:
                        b.truth_rng = np.random.default_rng(seed)
                    assert commitment(b) == identity
                    rng_identity = digest(b.truth_rng.bit_generator.state)
                    b.callback.selector = 'base_sac'
                    result, rows = continuation(b, tick, option, definition['hold_ticks'])
                    lawful = dict(x=result['x'], descriptors=result['descriptors'], prefix=result['first_prefix'])
                    if legal is None:
                        legal = lawful
                    assert lawful == legal, (identifier, future_id, option)
                    err = float(np.max(abs(np.asarray([r['physical_input'] for r in rows[:2]])-
                                               np.asarray(result['first_prefix'])[:len(rows[:2])])))
                    prefix_error = max(prefix_error, err)
                    states_two = np.asarray([r['state_after'] for r in rows[:2]])
                    if first_two_reference is None:
                        first_two_reference = states_two
                    # Future target motion cannot alter the already committed
                    # ego commands or states. Terminal branches may be shorter.
                    n = min(len(states_two), len(first_two_reference))
                    prefix_error = max(prefix_error, float(np.max(abs(states_two[:n]-first_two_reference[:n]))))
                    assert prefix_error < 1e-10
                    trace = out/'traces'/f'{identifier}_f{future_id}_o{option}.jsonl.gz'
                    write_trace(trace, rows)
                    result.update(case_id=case['id'], map_group=case['map_group'], split=case['data_split'],
                        profile=case['data_profile'], behavior=behavior, probe_tick=tick, planned_probe=probe,
                        future_id=future_id, future_rng_seed=None if future_id == 0 else seed,
                        future_rng_sha256=rng_identity, snapshot_sha256=sha(snapshot_path),
                        commitment_sha256=identity, trace=trace.as_posix(), trace_sha256=sha(trace),
                        current_truth_preserved=True, new_actual_branch=True)
                    if behavior == 'base_sac' and future_id == 0 and option == 0:
                        noops.append((tick, rows))
                    group.append(result)
                    branch_steps += len(rows); branches += 1
                    b.close()
                assert len({r['future_rng_sha256'] for r in group}) == 1
                futures.append(group)
            if count == 1:
                # Empty-target physics has no target-future dependence. Reuse
                # exactly identical labels, identifying these as reused cells.
                for future_id in range(1, definition['futures']):
                    futures.append([dict(r, future_id=future_id, new_actual_branch=False,
                                         reused_from_future=0) for r in futures[0]])
                    reused_futures += 3
            save(out/'groups'/f'{identifier}.json', dict(case=case, behavior=behavior, probe_tick=tick,
                commitment_sha256=identity, snapshot=snapshot_path.as_posix(),
                snapshot_sha256=sha(snapshot_path), futures=futures))
            states += 1
        if targets and tick > targets[0]+definition['probe_slack']:
            raise RuntimeError(f'Missed dispatch near declared probe: {case["id"]}/{targets[0]}')
        if done or timeout:
            break
    for tick, rows in noops:
        expected = reference[tick:]
        assert len(rows) == len(expected)
        for a, b in zip(rows, expected):
            for key in ['state', 'state_after', 'physical_input']:
                noop_error = max(noop_error, float(np.max(abs(np.asarray(a[key])-b[key]))))
    assert noop_error < 1e-10
    reference_trace = out/'references'/f'{case["id"]}_{behavior}.jsonl.gz'
    write_trace(reference_trace, reference)
    env.close()
    return dict(case_id=case['id'], behavior=behavior, profile=case['data_profile'], states=states,
        branches=branches, reused_future_cells=reused_futures, branch_steps=branch_steps,
        reference_steps=reference_steps, complete_noop_replay_error=noop_error,
        prefix_physical_state_error=prefix_error, restored_snapshot_next_state_error=snapshot_error,
        clock_sha256=sha(clock_path), reference_trace=reference_trace.as_posix(), wall_s=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--case-limit', type=int)
    args = parser.parse_args()
    definition = read(args.config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for sub in ['snapshots', 'traces', 'groups', 'references']:
        (out/sub).mkdir()
    sources = [p for p in Path('src/local_goal').iterdir() if p.suffix in ['.py', '.c', '.so']]
    for p in sources:
        dest = out/'source'/p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    save(out/'source_sha256.json', {p.as_posix(): sha(p) for p in sources})
    save(out/'definition.json', dict(config=definition, config_sha256=sha(args.config), command=sys.argv))
    cases = definition['data_cases'][:args.case_limit]
    tasks = [(c, b, str(out), definition) for c in cases for b in definition['reference_behaviors']]
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(case_data, *task) for task in tasks]):
            row = future.result()
            jobs.append(row)
            print(json.dumps(row), flush=True)
            save(out/'status.json', dict(state='running', completed=len(jobs), expected=len(tasks),
                states=sum(r['states'] for r in jobs), branches=sum(r['branches'] for r in jobs)))
    csv_write(out/'jobs.csv', jobs)
    save(out/'completed.json', dict(state='completed', jobs=len(jobs),
        states=sum(r['states'] for r in jobs), branches=sum(r['branches'] for r in jobs),
        reused_future_cells=sum(r['reused_future_cells'] for r in jobs),
        reference_steps=sum(r['reference_steps'] for r in jobs), branch_steps=sum(r['branch_steps'] for r in jobs),
        complete_noop_replay_error=max(r['complete_noop_replay_error'] for r in jobs),
        prefix_physical_state_error=max(r['prefix_physical_state_error'] for r in jobs),
        restored_snapshot_next_state_error=max(r['restored_snapshot_next_state_error'] for r in jobs),
        new_actor_updates=0, independent_test_used=False, local_only=True))


if __name__ == '__main__':
    main()
