"""Exercise the new temporal feature code through an explicit lawful view."""
import argparse
import copy
from pathlib import Path

import numpy as np

from .common import read, save, sha, setup, load_base
from .conditional_fallback import ConditionalFallbackEnv, temporal_features
from .exact_cache import install
from .intervention_data import write_trace
from .remainder_release_data import clone
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


class LawfulTemporalView:
    allowed = {'lawful_history', 'tick', 'original_backup', 'safety', 'ego',
        'current', 'belief', '_pending_before_decide', '_fresh_feedback'}

    def __init__(self, env):
        object.__setattr__(self, '_env', env)

    def __getattribute__(self, name):
        if name not in LawfulTemporalView.allowed:
            raise AssertionError(f'Non-lawful feature read: {name}')
        return getattr(object.__getattribute__(self, '_env'), name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    cfg = read(args.config)
    setup(True)
    install()
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    case = cfg['data_cases'][1]
    base = read(cfg['base_config'])
    profile = 'trace_frozen'
    script, _ = script_for(base, case, profile)
    result = None

    class ContractEnv(ConditionalFallbackEnv):
        def before_final_schedule(self, selected, origin, timing, executor_ok):
            nonlocal result
            returned = super().before_final_schedule(selected, origin, timing, executor_ok)
            if result is None and self.conditional_event is not None:
                x, d = np.asarray(self.choice_event['x']), np.asarray(self.choice_event['descriptors'])
                first = temporal_features(LawfulTemporalView(self), x, d, selected, timing)
                other = clone(self)
                other.target = other.target+np.array([100., -100.])
                other.truth_edge = 0
                other.truth_rng = np.random.default_rng(194942)
                other.delay_script = copy.deepcopy(other.delay_script)
                for future in other.delay_script['ticks']:
                    future['planner_ms'] = 9999.
                second = temporal_features(LawfulTemporalView(other), x, d, selected, timing)
                assert np.array_equal(first[0], self.conditional_event['x'])
                assert np.array_equal(first[1], self.conditional_event['descriptors'])
                assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
                result = dict(passed=True, case_id=case['id'], profile=profile, tick=self.tick,
                    state_dim=len(first[0]), descriptor_dim=first[1].shape[-1],
                    lawful_whitelist=sorted(LawfulTemporalView.allowed),
                    evaluator_mutations=['hidden target position', 'hidden current edge',
                        'hidden future RNG', 'future delay script'],
                    mutations_physically_advanced=False, maximum_feature_error=0.,
                    online_hidden_truth_used=False, model_input_is_arrays_only=True,
                    actor_updates=0, optimizer_updates=0, independent_test=False,
                    config_sha256=sha(args.config),
                    source_sha256={p:sha(p) for p in [__file__, 'src/local_goal/conditional_fallback.py']})
                other.close()
            return returned

    controller = FrozenController(load_base('cuda'))
    env = ContractEnv(base, 'frozen_sac', controller, script=script)
    controller.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    records = []
    while result is None:
        _, _, done, truncated, _ = env.transition()
        records.append(env.last_record)
        assert not done and not truncated
    env.close()
    path, digest = write_trace(root/'lawful_prefix.jsonl.gz', records)
    result.update(actual_physical_intervals=len(records), trace=path, trace_sha256=digest)
    save(root/'completed.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
