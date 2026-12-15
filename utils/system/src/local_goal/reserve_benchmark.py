"""Paired development evaluation of the finite next-boundary reserve guard."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .common import read, save, sha, setup, csv_write
from .env import LocalEnv
from .reserve_guard import ReserveEnv, parity


class DiagnosticEnv(ReserveEnv):
    mechanism = 'original_feedback'
    parity_ticks = ()

    def decide(self, observation):
        if self.mechanism == 'original_feedback':
            control, timing = LocalEnv.decide(self, observation)
        else:
            self.reserve_mode = self.mechanism
            control, timing = super().decide(observation)
        if self.tick in self.parity_ticks:
            timing['backup_rollout_parity'] = parity(
                self.safety, self.ego, self.current, self.belief)
        if self.mechanism != 'original_feedback':
            reserve = timing.get('backup_reserve_guard', {})
            checked = timing.get('switch_recheck', {})
            timing['scheduled_guard_satisfied'] = bool(
                not timing['executor_deadline_miss'] and
                (checked.get('reserve_guard_passed', False) if timing['planner_accepted']
                 else reserve.get('guard_satisfied', False)))
            timing['scheduled_next_backup_value'] = (
                checked.get('next_backup_value') if timing['planner_accepted']
                else reserve.get('selected_next_value'))
        return control, timing


def summarize_trace(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream]
    timings = [r['timing'] for r in records]
    reserve = [t['backup_reserve_guard'] for t in timings if 'backup_reserve_guard' in t]
    values = [t['measured_complete_chain_wall_ms'] for t in timings]
    distance = sum(float(np.linalg.norm(np.array(r['state_after'][:2])-r['state'][:2])) for r in records)
    row.update(
        selected_nonfinite_steps=sum(not t['selected_finite'] for t in timings),
        no_finite_branch_steps=sum(r['finite_pairs'] == 0 for r in reserve) if reserve else None,
        feedback_guard_infeasible_steps=sum(r['guard_pairs'] == 0 for r in reserve) if reserve else None,
        scheduled_guard_pass_steps=sum(t.get('scheduled_guard_satisfied', False) for t in timings) if reserve else None,
        planner_guard_rejections=sum(
            'reserve_guard_passed' in t.get('switch_recheck', {}) and
            not t['switch_recheck']['reserve_guard_passed'] for t in timings),
        distance=distance, tv_per_distance=row['tv']/max(distance, 1e-12),
        measured_chain_mean_ms=float(np.mean(values)),
        measured_chain_p95_ms=float(np.percentile(values, 95)),
        measured_chain_p99_ms=float(np.percentile(values, 99)),
        measured_over_80ms_steps=sum(v > 80. for v in values),
        parity_checks=sum('backup_rollout_parity' in t for t in timings),
        parity_max_state_error=max((t['backup_rollout_parity']['state_error'] for t in timings
                                   if 'backup_rollout_parity' in t), default=None),
        parity_max_control_error=max((t['backup_rollout_parity']['control_error'] for t in timings
                                     if 'backup_rollout_parity' in t), default=None),
        diagnostic_parity_time_in_chain=False,
        measured_common_service_clock_separate=True)
    return row


def run_episode(case, mechanism, profile, folder, cfg, declaration):
    # The evaluator's environment binding is process-local. A worker completes
    # one synchronous episode before accepting the next task.
    from . import benchmark
    benchmark.LocalEnv = DiagnosticEnv
    DiagnosticEnv.mechanism = mechanism
    DiagnosticEnv.parity_ticks = declaration['parity_ticks']
    row = benchmark.episode(case, 'frozen_sac', None, profile, folder, cfg,
                            exact_cache=True)
    row.update(mechanism=mechanism, evaluation_scope='development_mechanism',
               policy_updates=0, online_hidden_truth_used=False)
    summarize_trace(row)
    save(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json', row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/local_reserve_v1_20261108.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--profiles', nargs='+')
    parser.add_argument('--mechanisms', nargs='+')
    args = parser.parse_args()
    setup(True)
    declaration = read(args.config)
    cfg = read(declaration['base_config'])
    case_ids = args.cases or declaration['cases']
    assert set(case_ids) <= set(declaration['cases'])
    cases = [dict(c, split='development_mechanism', verification_split='development_mechanism')
             for c in cfg['development_cases'] if c['id'] in case_ids]
    assert len(cases) == len(case_ids) and all(c['seed'] % 2 for c in cases)
    profiles = args.profiles or declaration['profiles']
    mechanisms = args.mechanisms or declaration['mechanisms']
    assert set(profiles) <= set(declaration['profiles'])
    assert set(mechanisms) <= set(declaration['mechanisms'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    definition = dict(declaration=declaration, cases=cases, profiles=profiles,
        mechanisms=mechanisms, base_config_sha256=sha(declaration['base_config']),
        declaration_sha256=sha(args.config), checkpoint=cfg['stage3c_checkpoint'],
        checkpoint_sha256=sha(cfg['stage3c_checkpoint']), policy_updates=0)
    if (output/'definition.json').exists():
        assert read(output/'definition.json') == definition
    else:
        save(output/'definition.json', definition)
        save(output/'config.json', cfg)
        import platform
        import torch
        from src.stage3d import native
        save(output/'runtime.json', dict(python=sys.version, platform=platform.platform(),
            numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), native_rollouts=native.lib is not None,
            cpu_workers=args.workers, command=sys.argv))
        modules = ['local_goal', 'stage2', 'stage2b', 'stage3a', 'stage3b',
                   'stage3c', 'stage3d', 'stage3e', 'stage4a', 'stage4b', 'stage4a_verification']
        sources = [p for module in modules for p in (Path('src')/module).iterdir()
                   if p.is_file() and p.suffix in ('.py', '.c', '.so')]
        for source in sources:
            target = output/'source'/source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        save(output/'source_sha256.json', {p.as_posix(): sha(p) for p in sources})
    pending = []
    for mechanism in mechanisms:
        for profile in profiles:
            folder = output/mechanism/profile
            for sub in ('rows', 'traces', 'events'):
                (folder/sub).mkdir(parents=True, exist_ok=True)
            for case in cases:
                target = folder/'rows'/f'{case["id"]}_frozen_sac.json'
                if not target.exists():
                    pending.append((case, mechanism, profile, str(folder), cfg, declaration))
    expected = len(cases)*len(profiles)*len(mechanisms)
    completed = expected-len(pending)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_episode, *task) for task in pending]):
            row = future.result()
            completed += 1
            print(json.dumps({k: row[k] for k in ('case_id', 'mechanism', 'profile', 'success',
                'geometric_contact', 'timeout', 'steps', 'selected_nonfinite_steps', 'wall_s')},
                ensure_ascii=False), flush=True)
            save(output/'status.json', dict(completed=completed, expected=expected,
                state='running' if completed < expected else 'completed'))
    rows = [read(p) for p in sorted(output.glob('*/*/rows/*.json'))]
    assert len(rows) == expected
    csv_write(output/'summary.csv', rows)
    save(output/'completed.json', dict(episodes=len(rows), new_episodes=len(pending),
        wall_s=time.perf_counter()-started, independent_test=False, policy_updates=0,
        complete_grid=True))


if __name__ == '__main__':
    main()
