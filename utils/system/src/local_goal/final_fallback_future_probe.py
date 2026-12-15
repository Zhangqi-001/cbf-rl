"""Resample only future plant RNG after one identical lawful history."""
import argparse
from pathlib import Path
import sys

import numpy as np

from .common import read, save, sha, setup, load_base
from .exact_cache import install
from .final_fallback_release import FinalFallbackReleaseEnv
from .intervention_data import outcome, write_trace
from .queue_application_check import verify_application
from .remainder_release_data import clone, run, error
from .remainder_release_plots import trace
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--pilot', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    definition, root = read(args.config), Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    # Declared before producing any outcome. The present target edge, position,
    # sensor history and committed queue are preserved; only later RNG draws vary.
    futures = [None, 19493001, 19493002, 19493003]
    case = definition['data_cases'][0]
    assert case['target_present']  # Offline cohort selection, never a policy input.
    profile = 'trace_frozen'
    sources = [__file__, 'src/local_goal/final_fallback_release.py',
        'src/local_goal/final_fallback_clock.py', 'src/local_goal/remainder_release_data.py',
        'src/local_goal/remainder_release.py']
    save(root/'declaration.json', dict(argv=[sys.executable, '-X', 'utf8', *sys.argv],
        config=args.config, config_sha256=sha(args.config), future_rng_seeds=futures,
        source_sha256={p: sha(p) for p in sources},
        experiment='conditional future RNG resampling after unchanged lawful history',
        no_target_state_or_sensor_mutation=True, online_hidden_truth_used=False,
        independent_test=False, new_actor_updates=0, local_gpu_only=True))
    setup(True)
    install()
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    cfg = read(definition['base_config'])
    script, _ = script_for(cfg, case, profile)
    controller = FrozenController(load_base('cuda'))
    env = FinalFallbackReleaseEnv(cfg, 'frozen_sac', controller, script=script)
    controller.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    pilot = Path(args.pilot)/case['id']/profile
    original = read(pilot/'group.json')
    tick = original['probe_tick']
    prefix = []
    while env.tick < tick:
        env.transition()
        prefix.append(env.last_record)
    assert error(prefix, trace(pilot/'reference.jsonl.gz')[:tick]) == 0.
    snapshot = clone(env)
    intervals = len(prefix)
    results = []
    for seed in futures:
        folder = root/('historical_future' if seed is None else f'future_{seed}')
        folder.mkdir()
        branches = []
        for choice in range(5):
            branch = clone(snapshot)
            branch.forced_choice = choice
            if seed is not None:
                branch.truth_rng = np.random.default_rng(seed)
            records = run(branch)
            intervals += len(records)
            assert branch.choice_event['x'] == original['x']
            assert branch.choice_event['descriptors'] == original['descriptors']
            label = outcome(branch, records, 12)
            label['application_check'] = verify_application(records, cfg)
            path, digest = write_trace(folder/f'choice_{choice}.jsonl.gz', records)
            label.update(choice=choice, trace=path, trace_sha256=digest)
            if seed is None:
                assert error(records, trace(pilot/f'choice_{choice}.jsonl.gz')) == 0.
            branches.append(label)
            branch.close()
        utilities = [r['utility'] for r in branches]
        results.append(dict(future_rng_seed=seed, branches=branches,
            offline_best_choice=int(np.argmax(utilities)),
            paired_utility=[value-utilities[0] for value in utilities]))
        save(folder/'outcomes.json', results[-1])
        print(dict(future_rng_seed=seed, outcomes=[(r['success'], r['contact'],
            r['timeout']) for r in branches]), flush=True)
    snapshot.close()
    env.close()
    save(root/'completed.json', dict(state='completed', case_id=case['id'], probe_tick=tick,
        actual_continuation_rollouts=5*len(futures), actual_replay_prefix_intervals=len(prefix),
        actual_physical_intervals=intervals, new_full_start_reference_episodes=0,
        identical_lawful_features_across_futures=True, historical_physical_error=0.,
        new_gpu_optimizer_updates=0, actor_updates=0, independent_test=False,
        seed_is_one_conditional_future_not_an_independent_map=True, results=results))
    print(dict(state='completed', continuations=5*len(futures), intervals=intervals), flush=True)


if __name__ == '__main__':
    main()
