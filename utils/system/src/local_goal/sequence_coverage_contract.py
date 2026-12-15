"""Lawful-field test for the new sequence generator, without future advance."""
import argparse
import copy
from pathlib import Path

import numpy as np

from .common import read, save, setup, load_base, sha
from .exact_cache import install
from .intervention import InterventionEnv, clone, context, candidate_bank, diagnostic_subset
from .intervention_data import write_trace
from .multifuture_contract import LawfulView
from .sequence_coverage import coverage_plans
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_sequence_coverage_20261108.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup(True)
    import torch
    torch.cuda.set_per_process_memory_fraction(.08)
    torch.zeros(1, device='cuda')
    install()
    definition = read(args.config)
    cfg = read(definition['base_config'])
    case = definition['cases'][0]
    script, _ = script_for(cfg, case, case['reference_profile'])
    callback = FrozenController(load_base('cuda'))
    InterventionEnv.parameters = definition['parameters']
    env = InterventionEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    try:
        env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
        for _ in range(definition['probe_ticks'][0]):
            _, _, done, truncated, _ = env.transition()
            assert not done and not truncated
            rows.append(env.last_record)
        path, hsh = write_trace(out/'prefix.jsonl.gz', rows)
        a, b = clone(env), clone(env)
        try:
            b.target += np.array([100., -100.])
            b.truth_edge = 0
            b.truth_rng = np.random.default_rng(298433)
            b.hidden_exists = not b.hidden_exists
            b.delay_script = copy.deepcopy(b.delay_script)
            for tick in b.delay_script['ticks']:
                tick['planner_ms'] = 9999.
            assert np.array_equal(context(a), context(b))
            left, left_meta = coverage_plans(LawfulView(a), definition)
            right, right_meta = coverage_plans(LawfulView(b), definition)
            assert [r['id'] for r in left] == [r['id'] for r in right]
            error = max(float(np.max(abs(x['plan'].controls-y['plan'].controls)))
                        for x, y in zip(left, right))
            assert error == 0.
            old_pack = candidate_bank(LawfulView(a), definition['parameters'])
            old_proposals = diagnostic_subset(old_pack)
            result = dict(passed=True, physical_intervals=len(rows),
                prefix=path, prefix_sha256=hsh, control_difference_under_hidden_mutation=error,
                proposed_ids=[r['id'] for r in left], old_three_candidate_ids=old_proposals,
                lawful_view_excludes=['target', 'truth_edge', 'truth_rng', 'hidden_exists', 'delay_script'],
                mutated_world_physically_advanced=False, independent_test=False,
                actor_updates=0, online_hidden_truth_used=False,
                config_sha256=sha(args.config), source_sha256=sha('src/local_goal/sequence_coverage.py'))
            save(out/'completed.json', result)
            print(result, flush=True)
        finally:
            a.close()
            b.close()
    finally:
        env.close()


if __name__ == '__main__':
    main()
