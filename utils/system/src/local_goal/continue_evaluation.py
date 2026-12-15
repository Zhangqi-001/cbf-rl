"""Finish fixed, already-authorized evaluations as their dependencies complete.

This runner never reads test outcomes to select policies or modify experiments.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT, read, save, sha


def wait_receipt(folder, filename):
    from .refresh_status import live_runs
    while not (folder/filename).exists():
        if folder.resolve() not in live_runs():
            # A producer may write its receipt and exit while process_iter is
            # collecting its snapshot. Check the authoritative file again.
            if (folder/filename).exists():
                break
            raise RuntimeError(f'Dependency exited without {filename}: {folder}')
        time.sleep(15)
    receipt = read(folder/filename)
    if filename == 'run.json':
        assert receipt['status'] == 'completed' and receipt['physical_steps'] == 500000
        assert receipt['parameters_finite'] and (folder/'final_model.zip').exists()
    else:
        assert receipt.get('complete_grid', receipt.get('complete', False)), folder
    return receipt


def manifest(path, contents):
    if path.exists():
        assert read(path) == contents, f'Preserve frozen policy manifest: {path}'
    else:
        save(path, contents)
    return path.as_posix()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chain', required=True, choices=['baseline0', 'baseline1', 'main'])
    args = parser.parse_args()
    queue = ROOT/'evaluation_queue'/args.chain
    queue.mkdir(parents=True, exist_ok=True)
    events = []

    def run(name, module, *arguments, completion=None):
        if completion and completion.exists():
            receipt = read(completion)
            assert receipt.get('complete_grid', True), completion
            return
        command = [sys.executable, '-X', 'utf8', '-u', '-m', f'src.local_goal.{module}', *map(str, arguments)]
        with (queue/f'{name}.stdout.log').open('a', encoding='utf-8') as stdout, \
             (queue/f'{name}.stderr.log').open('a', encoding='utf-8') as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            event = dict(name=name, command=command, pid=process.pid,
                started_at=datetime.now(timezone.utc).isoformat(), status='running')
            events.append(event)
            save(queue/'status.json', dict(chain=args.chain, jobs=events, status='running'))
            print(dict(started=name, pid=process.pid), flush=True)
            code = process.wait()
            event.update(exit_code=code, status='completed' if code == 0 else 'failed',
                ended_at=datetime.now(timezone.utc).isoformat())
            save(queue/'status.json', dict(chain=args.chain, jobs=events, status=event['status']))
            if code:
                raise RuntimeError(f'{name} failed; see {queue/name}.stderr.log')
            if completion:
                assert completion.exists(), completion
                assert read(completion).get('complete_grid', True), completion
    if args.chain.startswith('baseline'):
        index = int(args.chain[-1])
        wait_receipt(ROOT/'evaluation'/f'independent_baselines_part{index}', 'completed.json')
        target = ROOT/'evaluation'/f'independent_baselines_part{index+2}'
        run(f'baseline_part{index+2}', 'benchmark', '--split', 'independent', '--methods', 'frozen_sac',
            '--policies', 'configs/local_goal_plain500k_policies.json', '--map-shard', index+2,
            '--map-shards', 4, '--workers', 2 if index == 0 else 4,
            '--cpu-offset', 28 if index == 0 else 0, '--cpu-count', 4 if index == 0 else 16,
            '--exact-cache', '--output', target, completion=target/'completed.json')
    else:
        train = ROOT/'training/masked_outcome_seed194501'
        wait_receipt(train, 'run.json')
        candidate = {'masked_outcome_residual_500k': dict(checkpoint=(train/'final_model.zip').as_posix(),
            kind='residual', physical_steps=500000, seed=194501)}
        policies = manifest(Path('configs/local_goal_candidate500k_policies.json'), candidate)
        save(queue/'frozen_policy.json', dict(policies=candidate, sha256=sha(train/'final_model.zip'),
            selection='predeclared final 500000 physical steps',
            test_manifest_sha256=sha(ROOT/'independent_freeze_v2.json'),
            frozen_before_evaluation=True, model_selection_from_independent_test=False))
        development = ROOT/'evaluation/masked_actor500k_development'
        run('candidate_development', 'benchmark', '--split', 'development', '--methods', '--policies', policies,
            '--workers', 4, '--cpu-offset', 0, '--cpu-count', 16, '--exact-cache', '--record-features',
            '--output', development, completion=development/'completed.json')
        run('candidate_replay_gradients', 'replay_gradients', '--checkpoint', train/'checkpoints/final',
            '--value', ROOT/'models/masked_outcome_v3b/value.pt', '--output', ROOT/'diagnosis/actor_replay_final_20261108',
            completion=ROOT/'diagnosis/actor_replay_final_20261108/receipt.json')
        run('candidate_development_gradients', 'policy_diagnostics', '--evaluation', development,
            '--policies', policies, '--value', ROOT/'models/masked_outcome_v3b/value.pt',
            '--manifest', ROOT/'models/masked_outcome_v3b/frozen_training_manifest.json',
            '--output', ROOT/'diagnosis/actor_development_final_20261108',
            completion=ROOT/'diagnosis/actor_development_final_20261108/receipt.json')
        existing = [ROOT/'evaluation'/n for n in ['development_layers_v3_cached', 'plain500k_development',
            'masked_v3b_selector_development', 'masked_v3b_ablation_development']]
        run('development_comparison', 'comparison', '--runs', *existing, development,
            '--references', 'frozen_sac', 'plain_residual_500k', 'masked_v3b_selector',
            '--output', ROOT/'analysis/masked_actor500k_development',
            '--report', 'research/LOCAL_GOAL_ACTOR500K_COMPARISON.md',
            completion=ROOT/'analysis/masked_actor500k_development/receipt.json')
        run('candidate_key_cases', 'key_cases', '--runs', *existing[:3], development,
            '--methods', 'frozen_sac', 'plain_residual_500k', 'masked_outcome_residual_500k', 'masked_v3b_selector',
            '--figures', '--output', ROOT/'analysis/masked_actor500k_key_cases',
            completion=ROOT/'analysis/masked_actor500k_key_cases/receipt.json')
        external = ROOT/'external/native_transfer_candidate100'
        run('candidate_external100', 'external_native', '--policies', policies, '--episodes', 100,
            '--seed-start', 194700, '--cpu-offset', 28, '--cpu-count', 4,
            '--output', external, completion=external/'completed.json')
        wall_policies = dict(frozen_sac=dict(kind='frozen', checkpoint=read('configs/local_goal_v1.json')['stage3c_checkpoint']),
            **read('configs/local_goal_plain500k_policies.json'), **candidate,
            **read('configs/local_goal_masked_v3b_selector.json'))
        wall_manifest = manifest(Path('configs/local_goal_wall_comparison_20261108.json'), wall_policies)
        wall = ROOT/'wall/matched500k_20261108'
        run('matched_actual_wall', 'wall', '--policies', wall_manifest, '--exact-cache', '--prepare-viewpoints',
            '--cpu-offset', 28, '--cpu-count', 4, '--output', wall, completion=wall/'completed.json')
        run('matched_runtime_report', 'runtime', '--run', wall, '--report', 'research/LOCAL_GOAL_RUNTIME_COMPARISON.md')
        # All three final candidate seeds and both remaining plain seeds are
        # evaluated separately in a frozen, paired two-shard grid. Never launch
        # a duplicate first-seed independent evaluation from this report chain.
    save(queue/'completed.json', dict(chain=args.chain, jobs=events, completed=True,
        policy_selection_from_test=False, remote_connection=False))
    print(dict(completed_chain=args.chain), flush=True)


if __name__ == '__main__':
    main()
