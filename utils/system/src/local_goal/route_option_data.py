"""Paired finite-duration options followed by the unchanged base controller."""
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
from .route_options import OptionController, OptionEnv, NAMES, clone
from .branch_contact import classify
from src.stage4b.evaluate import script_for


def continuation(env, tick, option, hold):
    controller = env.callback
    controller.force_option = option
    controller.force_until = tick+hold
    controller.record_features = True
    controller.record_prefix = True
    controller.decisions = []
    rows = []
    while True:
        _, _, done, timeout, _ = env.transition()
        rows.append(env.last_record)
        if done or timeout:
            break
    audit = classify(env, rows)
    decision = controller.decisions[0]
    timing = [r['timing'] for r in rows]
    # Window validity belongs to the first candidate planner's path. It is
    # independent of whether the delayed request was ultimately accepted.
    first_result = next(t for t in timing if t['planner_launched'])
    paths = np.asarray(first_result['planner_return_path'])
    success = bool(rows[-1]['success'])
    contact = bool(audit['geometric_contact'])
    wait = env.cfg['dt']*sum(r['state_after'][3] < .1 for r in rows)
    full_at_boundary = [bool(t['selected_finite']) for t in timing if t['route_option']['dispatch']]
    initial_window = bool(first_result['route_option']['dispatch'].get('candidate_window_pass', False))
    result = dict(option=option, option_name=NAMES[option], hold_ticks=hold,
        success=success, contact=contact, timeout=bool(rows[-1]['timeout']),
        collision_flag=bool(rows[-1]['collision']), **audit,
        prefix_feasibility=decision['committed_prefix_constraints_pass'],
        window_feasibility=initial_window,
        next_dispatch_finite=full_at_boundary[1] if len(full_at_boundary) > 1 else bool(success),
        steps=len(rows), waiting_s=wait,
        no_backup_steps=sum(t['continuation_scope'] == 'best_effort_no_valid_backup' for t in timing),
        nonfinite_steps=sum(not t['selected_finite'] for t in timing),
        task_value=float(success)-float(contact)-.1*float(rows[-1]['timeout'])-.001*len(rows),
        x=decision['x'], descriptors=decision['descriptors'],
        first_prefix=decision['prefix'], first_state_after=rows[0]['state_after'],
        first_input=rows[0]['physical_input'], first_scheduled=timing[0]['scheduled_action'],
        terminal_state=rows[-1]['state_after'], first_planner_path_end=paths[-1].tolist(),
        offline_truth_labels_only=True)
    return result, rows


def case_data(case, profile, output, definition):
    setup()
    import torch
    torch.set_num_threads(1)
    from .exact_cache import install
    install()
    cfg = read(definition['base_config'])
    control = OptionController(load_base(), definition)
    control.record_features = True
    script, _ = script_for(cfg, case, profile)
    env = OptionEnv(cfg, 'frozen_sac', control, script=script)
    control.env = env
    env.reset(options={'case_seed': case['seed'], 'dynamic_seed': case['dynamic_seed']})
    output = Path(output)
    branches = 0
    reference_steps = 0
    branch_steps = 0
    states = 0
    reference = []
    noops = []
    started = time.perf_counter()
    while True:
        tick = env.tick
        snapshot = clone(env) if tick in definition['probe_ticks'] else None
        _, _, done, timeout, info = env.transition()
        reference.append(env.last_record)
        reference_steps += 1
        if snapshot is not None and info['timing']['planner_launched']:
            group = []
            for option in range(3):
                b = clone(snapshot)
                result, rows = continuation(b, tick, option, definition['hold_ticks'])
                result.update(case_id=case['id'], map_group=case['map_group'], seed=case['seed'],
                    profile=profile, probe_tick=tick, split=case['data_split'])
                trace = output/'traces'/f'{case["id"]}_{profile}_{tick}_{option}.jsonl.gz'
                trace.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(trace, 'wt', encoding='utf-8') as stream:
                    for row in rows:
                        stream.write(json.dumps(row, separators=(',', ':'),
                            default=lambda z: z.tolist() if isinstance(z, np.ndarray) else z.item())+'\n')
                result.update(trace=trace.as_posix(), trace_sha256=sha(trace))
                group.append(result)
                if option == 0:
                    noops.append((tick, rows))
                branch_steps += len(rows)
                b.close()
            # Every option starts with identical lawful information and already
            # committed commands; no-op must preserve the original next step.
            error = max(np.max(abs(np.asarray(group[0]['first_state_after'])-env.ego)),
                        np.max(abs(np.asarray(group[0]['first_input'])-env.last_record['physical_input'])),
                        np.max(abs(np.asarray(group[0]['first_scheduled'])-env.last_record['timing']['scheduled_action'])))
            assert error < 1e-10, error
            for result in group:
                assert result['x'] == group[0]['x'] and result['descriptors'] == group[0]['descriptors']
                assert result['first_prefix'] == group[0]['first_prefix']
                assert result['first_input'] == group[0]['first_input']
                result['baseline_first_step_error'] = float(error)
            save(output/'groups'/f'{case["id"]}_{profile}_{tick}.json', group)
            branches += 3
            states += 1
        if done or timeout:
            break
    env.close()
    replay_error = 0.
    for tick, rows in noops:
        expected = reference[tick:]
        assert len(rows) == len(expected)
        for left, right in zip(rows, expected):
            for key in ['state', 'state_after', 'physical_input']:
                replay_error = max(replay_error, float(np.max(abs(np.asarray(left[key])-right[key]))))
            replay_error = max(replay_error, float(np.max(abs(
                np.asarray(left['timing']['scheduled_action'])-right['timing']['scheduled_action']))))
    assert replay_error < 1e-10, replay_error
    return dict(case_id=case['id'], profile=profile, states=states, branches=branches,
        branch_steps=branch_steps, reference_steps=reference_steps,
        complete_noop_replay_error=replay_error, wall_s=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--case-limit', type=int)
    args = parser.parse_args()
    definition = read(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/'definition.json', dict(config=definition, config_sha256=sha(args.config), command=sys.argv))
    modules = ['local_goal', 'stage2', 'stage2b', 'stage3a', 'stage3b', 'stage3c',
               'stage3d', 'stage3e', 'stage4a', 'stage4b', 'stage4a_verification', 'unstructured_v1']
    sources = [p for module in modules for p in (Path('src')/module).iterdir()
               if p.is_file() and p.suffix in ['.py', '.c', '.so']]
    for source in sources:
        target = output/'source'/source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    save(output/'source_sha256.json', {p.as_posix(): sha(p) for p in sources})
    cases = definition['data_cases'][:args.case_limit]
    tasks = [(case, profile, str(output), definition) for case in cases for profile in definition['data_profiles']]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(case_data, *task) for task in tasks]):
            row = future.result()
            rows.append(row)
            print(json.dumps(row), flush=True)
            save(output/'status.json', dict(state='running', completed=len(rows), expected=len(tasks),
                states=sum(r['states'] for r in rows), branches=sum(r['branches'] for r in rows)))
    csv_write(output/'jobs.csv', rows)
    save(output/'completed.json', dict(state='completed', jobs=len(rows),
        states=sum(r['states'] for r in rows), branches=sum(r['branches'] for r in rows),
        branch_steps=sum(r['branch_steps'] for r in rows), reference_steps=sum(r['reference_steps'] for r in rows),
        complete_noop_replay_error=max(r['complete_noop_replay_error'] for r in rows),
        new_actor_updates=0, independent_test=False))


if __name__ == '__main__':
    main()
