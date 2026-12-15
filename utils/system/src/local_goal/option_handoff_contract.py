"""Verify causal inputs, pilot parity and actual bounded handoff requests."""
import argparse
import copy
from pathlib import Path

import numpy as np

from .common import read, save, sha, setup, load_base
from .exact_cache import install
from .intervention import InterventionEnv, clone, context
from .intervention_data import write_trace
from .option_handoff import options, HandoffSelector, HandoffView, load
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True)
    p.add_argument('--models', required=True); p.add_argument('--output', required=True)
    args = p.parse_args()
    setup(True); install()
    import torch
    torch.cuda.set_per_process_memory_fraction(.08); torch.zeros(1, device='cuda')
    cfg = read(args.config); base = read(cfg['base_config']); case = cfg['data_cases'][12]
    script, _ = script_for(base, case, cfg['data_profiles'][12 % len(cfg['data_profiles'])])
    callback = FrozenController(load_base('cuda'))
    InterventionEnv.parameters = cfg['parameters']
    env = InterventionEnv(base, 'frozen_sac', callback, script=script); callback.env = env
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    records = []
    try:
        env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
        for _ in range(cfg['probe_ticks'][0]):
            _, _, done, truncated, _ = env.transition()
            assert not done and not truncated
            records.append(env.last_record)
        trace, hsh = write_trace(out/'prefix.jsonl.gz', records)
        spec = read(args.models)['coupled']; assert sha(spec['path']) == spec['sha256']
        model = load(spec['path'])
        a, b = clone(env), clone(env)
        try:
            b.target += np.array([100., -100.]); b.truth_edge = 0
            b.truth_rng = np.random.default_rng(783452); b.hidden_exists = not b.hidden_exists
            b.delay_script = copy.deepcopy(b.delay_script)
            for t in b.delay_script['ticks']:
                t['planner_ms'] = 9999.
            assert np.array_equal(context(a), context(b))
            _, ca, da = options(a, cfg['parameters'])
            _, cb, db = options(b, cfg['parameters'])
            assert ca == cb and np.array_equal(da, db)
            left = HandoffSelector(cfg, model).choose(a)
            right = HandoffSelector(cfg, model).choose(b)
            score_error = float(np.max(abs(np.asarray(left['scores'])-right['scores'])))
            assert score_error == 0. and left['candidate'] == right['candidate']
            pilot = read('results/local_option_handoff_20261108/data_pilot/'+case['id']+'/group_10.json')
            descriptor_error = float(np.max(abs(da-np.asarray(pilot['descriptors']))))
            context_error = float(np.max(abs(context(env)-np.asarray(pilot['x']))))
            assert descriptor_error == 0. and context_error == 0.
            forbidden_rejected = False
            try:
                HandoffView(env).target
            except AssertionError:
                forbidden_rejected = True
            assert forbidden_rejected
            view = HandoffView(env); view.force_until = 123
            assert env.force_until == 123
            save(out/'completed.json', dict(state='completed', passed=True,
                physical_intervals=len(records), trace=trace, trace_sha256=hsh,
                control_score_difference_under_hidden_mutation=score_error,
                pilot_descriptor_error=descriptor_error, pilot_context_error=context_error,
                hidden_reads_rejected=forbidden_rejected, handoff_write_forwarded=True,
                mutated_world_physically_advanced=False, independent_test=False,
                online_hidden_truth_used=False, actor_updates=0, model_sha256=spec['sha256']))
        finally:
            a.close(); b.close()
    finally:
        env.close()


if __name__ == '__main__':
    main()
