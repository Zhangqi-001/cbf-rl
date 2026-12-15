"""Minimize a scheduled-input assertion to one actual retained continuation."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, setup, load_base, sha
from .exact_cache import install
from .intervention import InterventionEnv
from .intervention_data import outcome, write_trace
from .sequence_coverage import coverage_plans
from .queue_application_check import verify_application
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--assert-all-scheduled', action='store_true')
    parser.add_argument('--verify-execution-semantics', action='store_true')
    args = parser.parse_args()
    setup(True)
    import torch
    torch.cuda.set_per_process_memory_fraction(.1)
    torch.zeros(1, device='cuda')
    install()
    definition = read('configs/local_sequence_coverage_20261108.json')
    cfg = read(definition['base_config'])
    case = definition['cases'][8]
    callback = FrozenController(load_base('cuda'))
    InterventionEnv.parameters = definition['parameters']
    script, _ = script_for(cfg, case, case['reference_profile'])
    env = InterventionEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    prefix = []
    rows = []
    try:
        env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
        for _ in range(10):
            env.transition()
            prefix.append(env.last_record)
        path, digest = write_trace(root/'prefix.jsonl.gz', prefix)
        proposals, _ = coverage_plans(env, definition)
        retained = [p for p in proposals if p['kind'] == 'retain_one_stage']
        selected = retained[1]
        env.set_branch(selected['plan'])
        env.force_until = env.tick+selected['execute_ticks']
        while True:
            _, _, done, truncated, _ = env.transition()
            rows.append(env.last_record)
            if done or truncated:
                break
        trace, trace_hash = write_trace(root/'branch.jsonl.gz', rows)
        errors = []
        for before, after in zip(rows, rows[1:]):
            error = float(np.max(abs(np.asarray(before['timing']['scheduled_action'])-after['physical_input'])))
            if error >= 1e-7:
                errors.append(dict(time=after['t'], error=error,
                    scheduled=before['timing']['scheduled_action'], physical=after['physical_input'],
                    before=before, after=after))
        summary = dict(case_id=case['id'], selected=selected['id'],
            physical_intervals=len(prefix)+len(rows), prefix=path, prefix_sha256=digest,
            trace=trace, trace_sha256=trace_hash, outcome=outcome(env, rows, selected['execute_ticks']),
            mismatch_count=len(errors), maximum_schedule_error=max((r['error'] for r in errors), default=0.),
            source_sha256=sha('src/local_goal/sequence_coverage.py'), actor_updates=0, independent_test=False)
        save(root/'completed.json', summary)
        save(root/'mismatches.json', errors)
        if args.verify_execution_semantics:
            checked = verify_application(rows, cfg)
            assert checked['valid_state_incompatibility_rejections'] == 1
            # A deliberately wrong retained input must still fail this guard.
            import copy
            bad = copy.deepcopy(rows)
            k = next(i for i, r in enumerate(bad) if r['t'] == errors[0]['time'])
            bad[k]['physical_input'][0] += .01
            rejected_bad_record = False
            try:
                verify_application(bad, cfg)
            except AssertionError:
                rejected_bad_record = True
            assert rejected_bad_record
            save(root/'execution_semantics_verified.json', dict(checked,
                wrong_retained_input_rejected=True, mutated_record_physically_advanced=False,
                source_sha256=sha('src/local_goal/queue_application_check.py')))
        print({k: v for k, v in summary.items() if k != 'outcome'}, flush=True)
        for row in errors[:3]:
            print(dict(time=row['time'], error=row['error'], scheduled=row['scheduled'], physical=row['physical'],
                application_state_error=row['after']['timing']['application_state_error'],
                incompatible_rejected=row['after']['timing']['incompatible_rejected'],
                prefix_before=row['before']['timing']['task_prefix'],
                prefix_after=row['after']['timing']['task_prefix']), flush=True)
        if args.assert_all_scheduled:
            assert not errors, 'scheduled-input mismatch reproduced'
    finally:
        env.close()


if __name__ == '__main__':
    main()
