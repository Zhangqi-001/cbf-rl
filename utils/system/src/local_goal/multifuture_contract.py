"""Check learned selection through a view excluding evaluator/future fields."""
import argparse
from pathlib import Path
import copy

import numpy as np

from .common import read, save, sha, setup, load_base
from .intervention import InterventionEnv, clone, context
from .intervention_data import write_trace
from .task_recourse import FrozenController
from .multifuture_recourse import JointSelector, load
from .exact_cache import install
from src.stage4b.evaluate import script_for


class LawfulView:
    allowed = {'ego', 'scheduled', 'current', 'safety', 'map', 'navigator', 'cfg', 'belief',
        'tick', 'nominal', 'current_observation_tick', 'last_timing', 'pending',
        'observe_cached', 'current_meta', 'set_branch'}

    def __init__(self, env):
        object.__setattr__(self, '_env', env)

    def __getattribute__(self, name):
        if name not in LawfulView.allowed:
            raise AssertionError(f'Online selector attempted non-whitelisted read: {name}')
        return getattr(object.__getattribute__(self, '_env'), name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_multifuture_recourse_fit_20261108.json')
    parser.add_argument('--models', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup(True); install()
    import torch
    torch.cuda.set_per_process_memory_fraction(.1)
    torch.zeros(1, device='cuda')
    cfg = read(args.config)
    case = cfg['data_cases'][0]
    base = read(cfg['base_config'])
    script, _ = script_for(base, case, cfg['data_profiles'][0])
    callback = FrozenController(load_base('cuda'))
    InterventionEnv.parameters = cfg['parameters']
    env = InterventionEnv(base, 'frozen_sac', callback, script=script)
    callback.env = env
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    traces = []
    try:
        env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
        for _ in range(cfg['probe_ticks'][0]):
            _, _, done, truncated, _ = env.transition()
            assert not done and not truncated
            traces.append(env.last_record)
        path, hsh = write_trace(out/'prefix.jsonl.gz', traces)
        specification = read(args.models)['distribution']
        assert sha(specification['path']) == specification['sha256']
        model = load(specification['path'])
        a, b = clone(env), clone(env)
        try:
            # These are deliberately invalid physical worlds, used only for
            # an information-flow check. No physical transition uses them.
            b.target = b.target+np.array([100., -100.])
            b.truth_edge = 0
            b.truth_rng = np.random.default_rng(91833)
            b.delay_script = copy.deepcopy(b.delay_script)
            for clock in b.delay_script['ticks']:
                clock['planner_ms'] = 9999.
            assert np.array_equal(context(a), context(b))
            first = JointSelector(cfg, model).choose(LawfulView(a))
            second = JointSelector(cfg, model).choose(LawfulView(b))
            assert first['scores'] is not None and second['scores'] is not None
            error = float(np.max(abs(np.asarray(first['scores'])-second['scores'])))
            assert error == 0. and first['candidate'] == second['candidate']
            result = dict(passed=True, physical_replay_intervals=len(traces), prefix=path, prefix_sha256=hsh,
                prediction_difference_under_evaluator_mutation=error, candidate=first['candidate'],
                lawful_view_excludes=['target', 'truth_edge', 'truth_rng', 'delay_script', 'hidden_exists'],
                evaluator_mutations_physically_advanced=False, actor_updates=0, independent_test=False,
                online_hidden_truth_used=False, config_sha256=sha(args.config), model_sha256=specification['sha256'])
            save(out/'completed.json', result)
            save(out/'choices.json', dict(original=first, mutated=second))
            print(result, flush=True)
        finally:
            a.close(); b.close()
    finally:
        env.close()


if __name__ == '__main__':
    main()
