"""Offline coverage experiment for executable one/two-stage manoeuvres.

Candidate generation sees only the lawful observation, occupancy and queue.
Every selected finite remainder goes through the preserved executor. Actual
task outcomes use evaluator truth only after the candidate list is fixed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, setup, load_base, csv_write
from .exact_cache import install
from .intervention import (InterventionEnv, clone, context, candidate_bank,
                           checked_plan, NAMES)
from .intervention_data import outcome, write_trace
from .plan_retention import FinitePlan
from .task_recourse import FrozenController, wrap
from .window_chain import bank, composed
from .expanded_intervention_benchmark import warm_worker
from .queue_application_check import verify_application
from src.stage4b.evaluate import script_for


def task_cost(env, states):
    """Outcome-free distance plus the turn required at the prefix endpoint."""
    states = np.atleast_2d(states)
    waypoints = env.navigator.waypoints[env.navigator.nearest(states[:, :2])]
    rel = waypoints-states[:, :2]
    angles = abs(wrap(np.arctan2(rel[:, 1], rel[:, 0])-states[:, 2]))
    return env.navigator.distance(states[:, :2])+angles/env.cfg['kmax']


def coverage_plans(env, definition):
    started = time.perf_counter()
    params = definition['parameters']
    h = params['moving_prefix_ticks']
    pack = candidate_bank(env, params, full=True)
    plans = []
    one = []
    for a in range(len(NAMES)):
        plan = checked_plan(env, pack, a, params)
        if plan is not None:
            row = dict(kind='one_stage', first=a, second=None, plan=plan,
                       execute_ticks=h,
                       cost=float(task_cost(env, pack['path'][h, a])[0]))
            plans.append(row)
            one.append(row)
    # A controlled diagnostic of releasing a short prefix versus retaining its
    # already verified full stop remainder. No input is made irrevocable.
    for row in sorted(one, key=lambda r: (r['cost'], r['first']))[:definition['retained_plans']]:
        plans.append(dict(row, kind='retain_one_stage',
                          execute_ticks=len(row['plan'].controls)-1))

    first_ids = np.flatnonzero([d['prefix_finite'] for d in pack['descriptions']])
    legal_pairs = []
    total_pairs = 0
    if len(first_ids):
        # All 14 second-stage feedback laws start from the exact first-stage
        # endpoint and previous input, with the same currently available map.
        first_path = pack['path'][:h+1, first_ids]
        first_inputs = pack['controls'][:h, first_ids]
        second_path, second_inputs = bank(pack['safety'], first_path[-1], first_inputs[-1])
        m = len(NAMES)
        prefix_path = np.concatenate([
            np.broadcast_to(first_path[:, :, None, :], (h+1, len(first_ids), m, 4)),
            second_path[1:h+1]], axis=0).reshape(2*h+1, -1, 4)
        prefix_inputs = np.concatenate([
            np.broadcast_to(first_inputs[:, :, None, :], (h, len(first_ids), m, 2)),
            second_inputs[:h]], axis=0).reshape(2*h, -1, 2)
        chained = composed(pack['safety'], pack['state'], pack['current'], env.belief,
                           prefix_path, prefix_inputs)
        costs = task_cost(env, prefix_path[-1])
        for i in np.flatnonzero(chained['finite'].any(axis=1)):
            good = np.flatnonzero(chained['finite'][i])
            suffix_cost = env.navigator.distance(chained['path'][12, i, :, :2])
            b = int(good[np.argmin(suffix_cost[good]-.01*chained['full'][i, good])])
            a = int(first_ids[i//m]); second = int(i % m)
            inputs = np.concatenate([pack['current'][None], prefix_inputs[:, i],
                                     chained['controls'][:, i, b]])
            plan = FinitePlan(env.tick, chained['whole'][:, i, b].copy(), inputs.copy(),
                              'two_stage_coverage', NAMES[a]+' then '+NAMES[second], NAMES[b])
            legal_pairs.append(dict(kind='two_stage', first=a, second=second, plan=plan,
                                    execute_ticks=2*h, cost=float(costs[i]),
                                    full_margin=float(chained['full'][i, b])))
        total_pairs = int(chained['finite'].sum())
    # Keep the task-best continuation of each distinct first feedback law,
    # then a bounded, declared number. Outcomes cannot influence this list.
    diverse = {}
    for row in sorted(legal_pairs, key=lambda r: (r['cost'], -r['full_margin'], r['first'], r['second'])):
        diverse.setdefault(row['first'], row)
    plans.extend(list(diverse.values())[:definition['two_stage_plans']])
    for i, row in enumerate(plans):
        row['id'] = f"{row['kind']}_a{row['first']}_b{row['second']}"
        detail, path, inputs = row['plan'].verify(pack['safety'], pack['state'],
                                                pack['current'], env.belief)
        assert detail['valid'], (row['id'], detail)
        assert len(row['plan'].path) == len(row['plan'].controls)+1
        assert np.max(abs(path-row['plan'].path)) < 1e-8
        row['initial_check'] = detail
    return plans, dict(tick=env.tick, one_stage_legal=len(one),
        short_legal_firsts=first_ids.tolist(), two_stage_legal_prefixes=len(legal_pairs),
        two_stage_finite_prefix_suffix_pairs=total_pairs,
        evaluated_proposals=len(plans), generation_ms=1000*(time.perf_counter()-started),
        selection_uses_outcomes=False, future_observations_assumed=False,
        online_hidden_truth_used=False, persistent_certified=False)


def job(case, index, profile, definition, folder):
    setup(True)
    install()
    cfg = read(definition['base_config'])
    script, latency_path = script_for(cfg, case, profile)
    callback = FrozenController(load_base('cuda'))

    class ConfiguredEnv(InterventionEnv):
        parameters = definition['parameters']

    env = ConfiguredEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    assert env.hidden_exists == case['target_present']
    root = Path(folder)/case['id']/profile
    resume = definition.get('_resume_cache', False)
    root.mkdir(parents=True, exist_ok=resume)
    reference = []
    snapshots = []
    results = []
    reused_continuations = 0
    new_branch_intervals = 0
    additional_reference_replay = 0
    started = time.perf_counter()
    try:
        while True:
            if env.tick in definition['probe_ticks']:
                snapshots.append(clone(env))
            _, _, done, truncated, _ = env.transition()
            reference.append(env.last_record)
            if done or truncated:
                break
        reference_file = root/'reference.jsonl.gz'
        if reference_file.exists():
            assert resume
            with gzip.open(reference_file, 'rt', encoding='utf-8') as stream:
                old = [json.loads(line) for line in stream]
            assert len(old) == len(reference)
            assert all(a[k] == b[k] for a, b in zip(old, reference)
                       for k in ['state', 'state_after', 'physical_input'])
            write_trace(root/'reference_replayed_for_resume.jsonl.gz', reference)
            additional_reference_replay = len(reference)
            reference_path, reference_hash = reference_file.as_posix(), sha(reference_file)
        else:
            reference_path, reference_hash = write_trace(reference_file, reference)
        reference_result = outcome(env, reference, definition['parameters']['moving_prefix_ticks'])
        if not (root/'reference_outcome.json').exists():
            save(root/'reference_outcome.json', dict(reference_result, trace=reference_path,
                                                    trace_sha256=reference_hash))
        for snapshot in snapshots:
            tick = snapshot.tick
            if resume and (root/f'group_{tick}.json').exists():
                cached = read(root/f'group_{tick}.json')['outcomes']
                results.extend(cached)
                reused_continuations += len(cached)
                snapshot.close()
                continue
            x = context(snapshot)
            plans, coverage = coverage_plans(snapshot, definition)
            group_rows = []
            for proposal in plans:
                trace_file = root/f"t{tick}_{proposal['id']}.jsonl.gz"
                cached_trace = trace_file.exists()
                assert not cached_trace or resume
                branch = None
                records = []
                try:
                    if cached_trace:
                        with gzip.open(trace_file, 'rt', encoding='utf-8') as stream:
                            records = [json.loads(line) for line in stream]
                        reused_continuations += 1
                        path, trace_hash = trace_file.as_posix(), sha(trace_file)
                    else:
                        branch = clone(snapshot)
                        branch.set_branch(proposal['plan'])
                        branch.force_until = tick+proposal['execute_ticks']
                        while True:
                            _, _, done, truncated, _ = branch.transition()
                            records.append(branch.last_record)
                            if done or truncated:
                                break
                        path, trace_hash = write_trace(trace_file, records)
                        new_branch_intervals += len(records)
                    result = outcome(snapshot, records, proposal['execute_ticks'])
                    assert result['first_input'] == reference[tick]['physical_input']
                    assert result['first_state_after'] == reference[tick]['state_after']
                    applications = verify_application(records, cfg)
                    used = [r['timing']['task_prefix'] for r in records
                            if r['timing']['task_prefix']['used']]
                    assert all(r['valid'] and r['strict_rest'] and r['full'] >= -1e-6 for r in used)
                    result.update({k: v for k, v in proposal.items() if k != 'plan'})
                    result.update(case_id=case['id'], map_group=case['map_group'], profile=profile,
                        tick=tick, reference_success=reference_result['success'],
                        reference_contact=reference_result['contact'], reference_timeout=reference_result['timeout'],
                        success_gained=bool(result['success'] and not reference_result['success']),
                        success_lost=bool(not result['success'] and reference_result['success']),
                        contact_added=bool(result['contact'] and not reference_result['contact']),
                        contact_removed=bool(not result['contact'] and reference_result['contact']),
                        schedule_application_error=applications['maximum_accepted_application_error'],
                        maximum_raw_schedule_difference=applications['maximum_raw_schedule_difference'],
                        valid_state_incompatibility_rejections=applications['valid_state_incompatibility_rejections'],
                        queue_rejections=applications['rejections'], trace=path, trace_sha256=trace_hash,
                        actor_updates=0, independent_test=False, diagnostic_offline_branches=True)
                    results.append(result)
                    group_rows.append(result)
                finally:
                    if branch is not None:
                        branch.close()
            coverage.update(case_id=case['id'], profile=profile, legal_context=x,
                            outcomes=group_rows, latency_sha256=sha(latency_path))
            save(root/f'group_{tick}.json', coverage)
            print(dict(case=case['id'], profile=profile, tick=tick,
                one_legal=coverage['one_stage_legal'], two_legal=coverage['two_stage_legal_prefixes'],
                branches=len(group_rows), gained=sum(r['success_gained'] for r in group_rows),
                contacts_added=sum(r['contact_added'] for r in group_rows)), flush=True)
            snapshot.close()
        result = dict(case_id=case['id'], map_group=case['map_group'], profile=profile,
            reference_outcome=reference_result, reference_intervals=len(reference),
            branch_intervals=sum(r['steps'] for r in results), branches=len(results),
            success_gained_branches=sum(r['success_gained'] for r in results),
            success_lost_branches=sum(r['success_lost'] for r in results),
            contacts_added_branches=sum(r['contact_added'] for r in results),
            contacts_removed_branches=sum(r['contact_removed'] for r in results),
            groups=len(snapshots), wall_s=time.perf_counter()-started,
            additional_reference_replay_intervals=additional_reference_replay,
            saved_continuations_reused_on_resume=reused_continuations,
            new_branch_intervals_in_this_job=new_branch_intervals,
            generation_source_sha256=sha(__file__))
        save(root/'completed.json', result)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_sequence_coverage_20261108.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--case-indices', nargs='+', type=int)
    parser.add_argument('--profiles', nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    definition = read(args.config)
    assert not definition['remote_allowed'] and not definition['independent_test']
    assert all(c['data_split'] == 'training' for c in definition['cases'])
    assert sha(definition['base_config']) == definition['base_config_sha256']
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=args.resume)
    metadata = dict(config=args.config, config_sha256=sha(args.config),
        source_sha256=sha(__file__), checkpoint_sha256=sha(read(definition['base_config'])['stage3c_checkpoint']),
        label_selection='offline_training_diagnosis_only', independent_test=False,
        online_hidden_truth_used=False, actor_updates=0)
    if args.resume:
        assert not (root/'completed.json').exists()
        assert read(root/'definition.json')['config_sha256'] == metadata['config_sha256']
        save(root/'resume_definition.json', metadata)
        save(root/'status_before_resume.json', read(root/'status.json'))
        definition = dict(definition, _resume_cache=True)
    else:
        save(root/'definition.json', metadata)
    indices = args.case_indices if args.case_indices is not None else range(len(definition['cases']))
    planned = [(definition['cases'][i], i, p, definition, str(root))
             for i in indices for p in (args.profiles or [definition['cases'][i]['reference_profile']])]
    spawn = multiprocessing.get_context('spawn')
    os.environ['OMP_NUM_THREADS'] = '1'
    rows = [read(root/case['id']/profile/'completed.json') for case, _, profile, _, _ in planned
            if args.resume and (root/case['id']/profile/'completed.json').exists()]
    tasks = [t for t in planned if not (root/t[0]['id']/t[2]/'completed.json').exists()]
    started = time.perf_counter()
    save(root/'status.json', dict(state='running', completed=len(rows), expected=len(planned)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
            initializer=warm_worker, initargs=(spawn.Lock(), str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *t) for t in tasks]):
            row = future.result()
            rows.append(row)
            save(root/'status.json', dict(state='running', completed=len(rows), expected=len(planned),
                physical_intervals=sum(r['reference_intervals']+r['branch_intervals'] for r in rows)))
    csv_write(root/'jobs.csv', rows)
    result = dict(state='completed', jobs=len(rows),
        reference_intervals=sum(r['reference_intervals'] for r in rows),
        branch_intervals=sum(r['branch_intervals'] for r in rows), branches=sum(r['branches'] for r in rows),
        success_gained_branches=sum(r['success_gained_branches'] for r in rows),
        success_lost_branches=sum(r['success_lost_branches'] for r in rows),
        contacts_added_branches=sum(r['contacts_added_branches'] for r in rows),
        contacts_removed_branches=sum(r['contacts_removed_branches'] for r in rows),
        additional_reference_replay_intervals=sum(r.get('additional_reference_replay_intervals', 0) for r in rows),
        saved_continuations_reused_on_resume=sum(r.get('saved_continuations_reused_on_resume', 0) for r in rows),
        wall_s=time.perf_counter()-started, actor_updates=0, independent_test=False)
    save(root/'completed.json', result)
    save(root/'status.json', dict(result, completed=len(rows), expected=len(planned)))
    print(result, flush=True)


if __name__ == '__main__':
    main()
