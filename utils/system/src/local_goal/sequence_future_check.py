"""Test hindsight-selected training witnesses under additional paired futures.

This supplies training diagnostics, never an independently selected policy or
test score. Selection is frozen before any of the new futures are advanced.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, setup, load_base, csv_write
from .exact_cache import install
from .intervention import InterventionEnv, clone, context
from .intervention_data import outcome, write_trace
from .sequence_coverage import coverage_plans
from .task_recourse import FrozenController
from .expanded_intervention_benchmark import warm_worker
from src.stage4b.evaluate import script_for


def job(case, chosen, definition, folder):
    setup(True)
    install()
    cfg = read(definition['base_config'])
    callback = FrozenController(load_base('cuda'))

    class ConfiguredEnv(InterventionEnv):
        parameters = definition['parameters']

    script, _ = script_for(cfg, case, chosen['profile'])
    env = ConfiguredEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    root = Path(folder)/case['id']
    root.mkdir(exist_ok=False)
    started = time.perf_counter()
    rows = []
    prefix = []
    try:
        env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
        for _ in range(chosen['tick']):
            _, _, done, truncated, _ = env.transition()
            assert not done and not truncated
            prefix.append(env.last_record)
        path, hsh = write_trace(root/'prefix.jsonl.gz', prefix)
        proposals, _ = coverage_plans(env, definition)
        proposal = next(p for p in proposals if p['id'] == chosen['id'])
        legal_context = context(env)
        for future in range(1, definition['witness_future_draws']+1):
            seed = definition['witness_future_seed']+101*case['seed']+17*chosen['tick']+future
            paired = []
            for intervention in [False, True]:
                branch = clone(env)
                branch.truth_rng = np.random.default_rng(seed)
                assert np.array_equal(context(branch), legal_context)
                assert np.array_equal(branch.target, env.target)
                if intervention:
                    branch.set_branch(proposal['plan'])
                    branch.force_until = chosen['tick']+proposal['execute_ticks']
                records = []
                try:
                    while True:
                        _, _, done, truncated, _ = branch.transition()
                        records.append(branch.last_record)
                        if done or truncated:
                            break
                    result = outcome(branch, records, proposal['execute_ticks'])
                    trace, digest = write_trace(root/f'f{future}_{int(intervention)}.jsonl.gz', records)
                    result.update(case_id=case['id'], future=future, future_seed=seed,
                                  intervention=intervention, trace=trace, trace_sha256=digest)
                    if intervention:
                        assert result['first_input'] == paired[0]['first_input']
                        assert result['first_state_after'] == paired[0]['first_state_after']
                    paired.append(result)
                    rows.append(result)
                finally:
                    branch.close()
            save(root/f'future_{future}.json', dict(future=future, outcomes=paired,
                success_gained=bool(paired[1]['success'] and not paired[0]['success']),
                success_lost=bool(not paired[1]['success'] and paired[0]['success']),
                contact_added=bool(paired[1]['contact'] and not paired[0]['contact']),
                contact_removed=bool(not paired[1]['contact'] and paired[0]['contact'])))
        result = dict(case_id=case['id'], map_group=case['map_group'], profile=chosen['profile'],
            selected_branch=chosen['id'], selected_tick=chosen['tick'],
            prefix_intervals=len(prefix), continuation_intervals=sum(r['steps'] for r in rows),
            actual_continuations=len(rows), prefix=path, prefix_sha256=hsh,
            future_pairs=[read(root/f'future_{i}.json') for i in range(1, definition['witness_future_draws']+1)],
            selection_uses_original_future=True, new_futures_used_for_selection=False,
            independent_test=False, actor_updates=0, wall_s=time.perf_counter()-started)
        save(root/'completed.json', result)
        print(dict(case=case['id'], selected=chosen['id'], futures=definition['witness_future_draws'],
                   successes=sum(r['success'] for r in rows if r['intervention']),
                   gained=sum(r['success_gained'] for r in result['future_pairs']),
                   lost=sum(r['success_lost'] for r in result['future_pairs']),
                   contacts_added=sum(r['contact_added'] for r in result['future_pairs'])), flush=True)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_sequence_coverage_20261108.json')
    parser.add_argument('--root', default='results/local_sequence_coverage_20261108')
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--allow-partial-coverage', action='store_true',
                        help='Use only completed case artifacts while another case is being repaired')
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.output)
    cfg = read(args.config)
    if not args.allow_partial_coverage:
        assert all(read(root/p/'completed.json')['state'] == 'completed' for p in ['pilot', 'main'])
    cfg = dict(cfg, witness_future_draws=3, witness_future_seed=2394017)
    options = [dict(r, group_source=p.as_posix()) for folder in ['pilot', 'main']
               for p in (root/folder).glob('*/*/group_*.json') for r in read(p)['outcomes'] if r['success_gained']]
    chosen = []
    rank = dict(one_stage=0, retain_one_stage=1, two_stage=2)
    for case in cfg['cases']:
        rows = [r for r in options if r['case_id'] == case['id']]
        if rows:
            assert any((root/p/case['id']/rows[0]['profile']/'completed.json').exists()
                       for p in ['pilot', 'main'])
            chosen.append(min(rows, key=lambda r: (r['tick'], rank[r['kind']], r['cost'], r['first'])))
    assert chosen
    out.mkdir(parents=True, exist_ok=False)
    save(out/'selection.json', dict(selected=chosen, future_draws=cfg['witness_future_draws'],
        future_seed=cfg['witness_future_seed'], rule='earliest original-future task success; one stage before retained before two stages; then lawful task cost',
        selection_uses_original_future=True, independent_test=False,
        source_cases_completed=True, other_case_repair_in_progress=args.allow_partial_coverage,
        source_sha256=sha(__file__), config_sha256=sha(args.config)))
    spawn = multiprocessing.get_context('spawn')
    results = []
    save(out/'status.json', dict(state='running', completed=0, expected=len(chosen)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
            initializer=warm_worker, initargs=(spawn.Lock(), str(out/'worker_startup.jsonl'))) as pool:
        tasks = [pool.submit(job, next(c for c in cfg['cases'] if c['id'] == r['case_id']), r, cfg, str(out)) for r in chosen]
        for future in as_completed(tasks):
            results.append(future.result())
            save(out/'status.json', dict(state='running', completed=len(results), expected=len(chosen)))
    pairs = [r for j in results for r in j['future_pairs']]
    result = dict(state='completed', selected_maps=len(results), paired_futures=len(pairs),
        actual_continuations=sum(r['actual_continuations'] for r in results),
        prefix_intervals=sum(r['prefix_intervals'] for r in results),
        continuation_intervals=sum(r['continuation_intervals'] for r in results),
        success_gained=sum(r['success_gained'] for r in pairs),
        success_lost=sum(r['success_lost'] for r in pairs),
        contacts_added=sum(r['contact_added'] for r in pairs),
        contacts_removed=sum(r['contact_removed'] for r in pairs),
        new_futures_used_for_selection=False, independent_test=False, actor_updates=0,
        source_sha256=sha(__file__))
    save(out/'completed.json', result)
    save(out/'status.json', dict(result, completed=len(results), expected=len(chosen)))
    csv_write(out/'jobs.csv', [{k: v for k, v in r.items() if k != 'future_pairs'} for r in results])
    print(result, flush=True)


if __name__ == '__main__':
    main()
