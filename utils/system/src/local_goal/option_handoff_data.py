"""Map-separated real paired continuations, all 14 laws and two release times."""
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
from .intervention import InterventionEnv, clone, context
from .intervention_data import outcome, write_trace
from .multifuture_recourse import event
from .option_handoff import options, option_plan
from .task_recourse import FrozenController
from .expanded_intervention_benchmark import warm_worker
from .queue_application_check import verify_application
from src.stage4b.evaluate import script_for


def job(case, index, definition, folder):
    root = Path(folder)/case['id']
    resume = definition.get('_resume', False)
    if resume and (root/'completed.json').exists():
        return read(root/'completed.json')
    setup(True); install()
    cfg = read(definition['base_config'])
    profile = definition['data_profiles'][index % len(definition['data_profiles'])]
    script, script_path = script_for(cfg, case, profile)
    callback = FrozenController(load_base('cuda'))
    InterventionEnv.parameters = definition['parameters']
    env = InterventionEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    assert env.hidden_exists == case['target_present']
    root.mkdir(exist_ok=resume)
    reference, snapshots, group_paths = [], [], []
    count = dict(reference_intervals=0, continuation_intervals=0, actual_noops=0,
                 actual_options=0, reused_reference_intervals=0, application_rejections=0,
                 additional_reference_replay_intervals=0, cached_continuations_reused=0)
    began = time.perf_counter()
    try:
        while True:
            if env.tick in definition['probe_ticks']:
                snapshots.append(clone(env))
            _, _, done, truncated, _ = env.transition()
            reference.append(env.last_record)
            if done or truncated:
                break
        reference_file = root/'reference.jsonl.gz'
        if resume and reference_file.exists():
            with gzip.open(reference_file, 'rt', encoding='utf-8') as stream:
                old = [json.loads(line) for line in stream]
            assert len(old) == len(reference)
            assert all(a[k] == b[k] for a, b in zip(old, reference)
                       for k in ['state', 'state_after', 'physical_input'])
            write_trace(root/'reference_replayed_for_resume.jsonl.gz', reference)
            count['additional_reference_replay_intervals'] = len(reference)
            path, hsh = reference_file.as_posix(), sha(reference_file)
        else:
            path, hsh = write_trace(reference_file, reference)
        count['reference_intervals'] = len(reference)
        for snapshot in snapshots:
            tick = snapshot.tick
            group_file = root/f'group_{tick}.json'
            if resume and group_file.exists():
                previous = read(group_file)
                assert previous['case_id'] == case['id'] and previous['profile'] == profile
                assert np.array_equal(np.asarray(previous['x'], np.float32), context(snapshot))
                for f in previous['futures']:
                    for result in f['outcomes']:
                        if result['reused_reference']:
                            count['reused_reference_intervals'] += result['steps']
                        else:
                            assert sha(result['trace']) == result['trace_sha256']
                            count['continuation_intervals'] += result['steps']
                            count['actual_noops' if result['candidate'] < 0 else 'actual_options'] += 1
                            count['cached_continuations_reused'] += 1
                        count['application_rejections'] += result['application_check']['valid_state_incompatibility_rejections']
                group_paths.append(group_file.as_posix()); snapshot.close()
                continue
            x = context(snapshot)
            pack, candidates, dd = options(snapshot, definition['parameters'], full=True)
            plans = {r['candidate']: option_plan(snapshot, pack, r, definition['parameters'])
                     for r in candidates if r['prefix_finite']}
            plans = {a: v for a, v in plans.items() if v[0] is not None}
            futures = []
            for fi in range(definition['future_draws'] if env.hidden_exists else 1):
                seed = definition['future_seed']+101*case['seed']+17*tick+fi
                outcomes = []
                for a in [-1, *plans]:
                    if a == -1 and fi == 0:
                        rows = reference[tick:]
                        result = outcome(env, rows, definition['parameters']['moving_prefix_ticks'])
                        result.update(trace=path, trace_sha256=hsh, trace_start=tick, reused_reference=True)
                        count['reused_reference_intervals'] += len(rows)
                    else:
                        trace_file = root/f't{tick}_f{fi}_a{a}.jsonl.gz'
                        cached = resume and trace_file.exists()
                        branch = None
                        rows = []
                        try:
                            if cached:
                                with gzip.open(trace_file, 'rt', encoding='utf-8') as stream:
                                    rows = [json.loads(line) for line in stream]
                                assert rows and (rows[-1]['success'] or rows[-1]['collision'] or rows[-1]['timeout'])
                                trace_path, trace_sha = trace_file.as_posix(), sha(trace_file)
                                count['cached_continuations_reused'] += 1
                            else:
                                branch = clone(snapshot)
                                if fi:
                                    branch.truth_rng = np.random.default_rng(seed)
                                assert np.array_equal(context(branch), x)
                                if a >= 0:
                                    plan, length = plans[a]
                                    branch.set_branch(plan); branch.force_until = tick+length
                                while True:
                                    _, _, done, truncated, _ = branch.transition()
                                    rows.append(branch.last_record)
                                    if done or truncated:
                                        break
                                trace_path, trace_sha = write_trace(trace_file, rows)
                            result = outcome(snapshot, rows, definition['parameters']['moving_prefix_ticks'])
                            result.update(trace=trace_path, trace_sha256=trace_sha, trace_start=0, reused_reference=False)
                            count['continuation_intervals'] += len(rows)
                            count['actual_noops' if a < 0 else 'actual_options'] += 1
                        finally:
                            if branch is not None:
                                branch.close()
                    application = verify_application(rows, cfg)
                    count['application_rejections'] += application['valid_state_incompatibility_rejections']
                    result.update(candidate=a, application_check=application)
                    if a >= 0:
                        assert result['first_input'] == outcomes[0]['first_input']
                        assert result['first_state_after'] == outcomes[0]['first_state_after']
                        used = [r['timing']['task_prefix'] for r in rows if r['timing']['task_prefix']['used']]
                        assert all(r['valid'] and r['strict_rest'] and r['full'] >= -1e-6 for r in used)
                        result.update(mode=candidates[a]['mode'], first=candidates[a]['first'],
                                      execute_ticks=plans[a][1])
                    outcomes.append(result)
                for result in outcomes:
                    result['delta_utility'] = result['utility']-outcomes[0]['utility']
                    result['joint_event'] = 4*event(outcomes[0])+event(result)
                    result['time_gain'] = -.001*(result['steps']-outcomes[0]['steps'])
                futures.append(dict(index=fi, future_seed=seed if fi else None, outcomes=outcomes))
            group = dict(case_id=case['id'], map_group=case['map_group'], data_split=case['data_split'],
                target_present=case['target_present'], profile=profile, probe_tick=tick,
                geometry_sha256=case['geometry_sha256'], latency_sha256=sha(script_path),
                x=x, descriptors=dd, candidate_descriptions=candidates, legal_ids=list(plans),
                futures=futures, identical_initial_legal_context=True,
                first_committed_interval_preserved=True, offline_truth_labels_only=True,
                persistent_certificate=False)
            target = root/f'group_{tick}.json'; save(target, group); group_paths.append(target.as_posix())
            print(dict(case=case['id'], tick=tick, legal_options=len(plans), futures=len(futures)), flush=True)
            snapshot.close()
        result = dict(case_id=case['id'], map_group=case['map_group'], data_split=case['data_split'],
                      groups=len(group_paths), group_paths=group_paths, wall_s=time.perf_counter()-began, **count)
        save(root/'completed.json', result)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--case-indices', nargs='+', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = read(args.config)
    assert cfg['local_gpu_only'] and not cfg['remote_allowed'] and not cfg['independent_test']
    assert sha(cfg['base_config']) == cfg['base_config_sha256']
    cfg['_resume'] = args.resume
    out = Path(args.output); out.mkdir(parents=True, exist_ok=args.resume)
    sources = ['src/local_goal/option_handoff_data.py', 'src/local_goal/option_handoff.py',
               'src/local_goal/intervention.py', 'src/local_goal/queue_application_check.py']
    definition_name = 'resume_definition.json' if args.resume else 'definition.json'
    save(out/definition_name, dict(config=args.config, config_sha256=sha(args.config),
        source_sha256={p: sha(p) for p in sources}, independent_test=False, actor_updates=0))
    ids = args.case_indices if args.case_indices is not None else range(len(cfg['data_cases']))
    tasks = [(cfg['data_cases'][i], i, cfg, str(out)) for i in ids]
    spawn = multiprocessing.get_context('spawn'); lock = spawn.Lock()
    os.environ['OMP_NUM_THREADS'] = '1'
    rows = []; start = time.perf_counter()
    save(out/'status.json', dict(state='running', completed=0, expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn,
         initializer=warm_worker, initargs=(lock, str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job, *task) for task in tasks]):
            row = future.result(); rows.append(row)
            save(out/'status.json', dict(state='running', completed=len(rows), expected=len(tasks),
                physical_intervals=sum(r['reference_intervals']+r['continuation_intervals']+
                    r.get('additional_reference_replay_intervals', 0) for r in rows)))
    csv_write(out/'jobs.csv', rows)
    result = dict(state='completed', cases=len(rows), groups=sum(r['groups'] for r in rows),
        physical_intervals=sum(r['reference_intervals']+r['continuation_intervals']+
            r.get('additional_reference_replay_intervals', 0) for r in rows),
        actual_noops=sum(r['actual_noops'] for r in rows), actual_options=sum(r['actual_options'] for r in rows),
        additional_reference_replay_intervals=sum(r.get('additional_reference_replay_intervals', 0) for r in rows),
        cached_continuations_reused=sum(r.get('cached_continuations_reused', 0) for r in rows),
        wall_s=time.perf_counter()-start, actor_updates=0, independent_test=False)
    save(out/'completed.json', result); save(out/'status.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
