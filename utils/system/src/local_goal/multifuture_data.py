"""Paired target futures at exactly identical causal decision snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import multiprocessing
import os
import time

import numpy as np

from .common import read, save, sha, csv_write, setup, load_base
from .exact_cache import install
from .intervention import InterventionEnv, clone, context, candidate_bank, checked_plan, diagnostic_subset, NAMES
from .intervention_data import outcome, write_trace
from .multifuture_recourse import descriptors, event
from .task_recourse import FrozenController
from .expanded_intervention_benchmark import warm_worker
from src.stage4b.evaluate import script_for


def job(case, index, definition, folder):
    setup(True)
    install()
    cfg = read(definition['base_config'])
    profile = definition['data_profiles'][index % len(definition['data_profiles'])]
    script, script_path = script_for(cfg, case, profile)
    callback = FrozenController(load_base('cuda'))
    InterventionEnv.parameters = definition['parameters']
    env = InterventionEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    assert env.hidden_exists == case['target_present']
    root = Path(folder)/case['id']
    root.mkdir(exist_ok=False)
    reference, snapshots, groups = [], [], []
    intervals = 0
    reused = 0
    actual_noops = 0
    actual_interventions = 0
    started = time.perf_counter()
    try:
        while True:
            if env.tick in definition['probe_ticks']:
                snapshots.append(clone(env))
            _, _, done, truncated, _ = env.transition()
            reference.append(env.last_record)
            if done or truncated:
                break
        reference_path, reference_sha = write_trace(root/'reference.jsonl.gz', reference)
        for snapshot in snapshots:
            tick = snapshot.tick
            x = context(snapshot)
            pack = candidate_bank(snapshot, definition['parameters'], full=True)
            d = descriptors(snapshot, pack)
            proposals = diagnostic_subset(pack)
            plans = {a: checked_plan(snapshot, pack, a, definition['parameters']) for a in proposals}
            plans = {a: p for a, p in plans.items() if p is not None}
            futures = []
            for future in range(definition['future_draws'] if env.hidden_exists else 1):
                future_seed = definition['future_seed']+101*case['seed']+17*tick+future
                outcomes = []
                for a in [-1, *plans]:
                    if a == -1 and future == 0:
                        records = reference[tick:]
                        result = outcome(env, records, definition['parameters']['moving_prefix_ticks'])
                        result.update(trace=reference_path, trace_sha256=reference_sha, trace_start=tick,
                                      reused_reference=True)
                        reused += len(records)
                    else:
                        branch = clone(snapshot)
                        if future:
                            # Offline evaluator changes only future turn randomness.
                            branch.truth_rng = np.random.default_rng(future_seed)
                        assert np.array_equal(context(branch), x)
                        assert np.array_equal(branch.target, snapshot.target)
                        if a >= 0:
                            branch.set_branch(plans[a])
                        records = []
                        try:
                            while True:
                                _, _, done, truncated, _ = branch.transition()
                                records.append(branch.last_record)
                                if done or truncated:
                                    break
                            result = outcome(branch, records, definition['parameters']['moving_prefix_ticks'])
                            path, hsh = write_trace(root/f't{tick}_f{future}_a{a}.jsonl.gz', records)
                            result.update(trace=path, trace_sha256=hsh, trace_start=0, reused_reference=False)
                            intervals += len(records)
                            actual_noops += a == -1
                            actual_interventions += a >= 0
                        finally:
                            branch.close()
                    result.update(candidate=a, name='no_op' if a < 0 else NAMES[a])
                    if a >= 0:
                        assert result['first_input'] == outcomes[0]['first_input']
                        assert result['first_state_after'] == outcomes[0]['first_state_after']
                    outcomes.append(result)
                for result in outcomes:
                    result['delta_utility'] = result['utility']-outcomes[0]['utility']
                    result['joint_event'] = 4*event(outcomes[0])+event(result)
                futures.append(dict(index=future, future_seed=None if future == 0 else future_seed, outcomes=outcomes))
            group = dict(case_id=case['id'], map_group=case['map_group'], data_split=case['data_split'],
                profile=profile, probe_tick=tick, geometry_sha256=case['geometry_sha256'],
                latency_sha256=sha(script_path), x=x, descriptors=d, proposal_ids=proposals,
                legal_ids=list(plans), futures=futures, identical_initial_legal_context=True,
                first_committed_interval_preserved=True, offline_truth_labels_only=True,
                persistent_certificate=False)
            path = root/f'group_{tick}.json'
            save(path, group)
            groups.append(path.as_posix())
            snapshot.close()
        result = dict(case_id=case['id'], map_group=case['map_group'], data_split=case['data_split'],
            groups=len(groups), group_paths=groups, reference_intervals=len(reference),
            continuation_intervals=intervals, no_op_suffix_intervals_reused=reused,
            actual_noop_continuations=actual_noops, actual_intervention_continuations=actual_interventions,
            wall_s=time.perf_counter()-started)
        save(root/'completed.json', result)
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/local_multifuture_recourse_20261108.json')
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--case-indices', nargs='+', type=int)
    args = p.parse_args()
    cfg = read(args.config)
    assert not cfg['remote_allowed'] and not cfg['independent_test']
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    sources = ['src/local_goal/multifuture_data.py', 'src/local_goal/multifuture_recourse.py',
               'src/local_goal/intervention.py', 'src/local_goal/intervention_data.py']
    save(out/'definition.json', dict(config=args.config, config_sha256=sha(args.config),
        source_sha256={f: sha(f) for f in sources}, independent_test=False, actor_updates=0))
    ids = args.case_indices if args.case_indices is not None else range(len(cfg['data_cases']))
    tasks = [(cfg['data_cases'][i], i, cfg, str(out)) for i in ids]
    spawn = multiprocessing.get_context('spawn')
    lock = spawn.Lock()
    rows = []
    started = time.perf_counter()
    os.environ['OMP_NUM_THREADS'] = '1'
    save(out/'status.json', dict(state='running', completed=0, expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
         initializer=warm_worker, initargs=(lock, str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *task) for task in tasks]):
            row = future.result()
            rows.append(row)
            print({k: v for k, v in row.items() if k != 'group_paths'}, flush=True)
            save(out/'status.json', dict(state='running', completed=len(rows), expected=len(tasks),
                groups=sum(r['groups'] for r in rows),
                physical_intervals=sum(r['reference_intervals']+r['continuation_intervals'] for r in rows)))
    csv_write(out/'jobs.csv', rows)
    result = dict(state='completed', cases=len(rows), groups=sum(r['groups'] for r in rows),
        physical_intervals=sum(r['reference_intervals']+r['continuation_intervals'] for r in rows),
        actual_noop_continuations=sum(r['actual_noop_continuations'] for r in rows),
        actual_intervention_continuations=sum(r['actual_intervention_continuations'] for r in rows),
        reused_noop_intervals=sum(r['no_op_suffix_intervals_reused'] for r in rows),
        wall_s=time.perf_counter()-started, actor_updates=0, independent_test=False)
    save(out/'completed.json', result)
    save(out/'status.json', dict(result, completed=len(rows), expected=len(tasks)))
    print(result, flush=True)


if __name__ == '__main__':
    main()
