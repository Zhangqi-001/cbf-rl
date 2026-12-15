"""Run the unchanged wall executor with project-local CPU contention isolated.

Only this workspace's declared evaluation/waiting processes are re-affinitized.
Original affinities are restored after the wall run, including on failures.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import psutil

from .common import ROOT, read, save, sha


def owned_processes():
    cwd = Path.cwd().resolve()
    modules = {'src.local_goal.benchmark', 'src.local_goal.finalize_comparison', 'src.local_goal.final_reports'}
    selected = {}
    for process in psutil.process_iter(['pid', 'cmdline']):
        try:
            command = process.info['cmdline'] or []
            if '-m' not in command or command[command.index('-m')+1] not in modules:
                continue
            if Path(process.cwd()).resolve() != cwd:
                continue
            selected[process.pid] = process
            for child in process.children(recursive=True):
                if child.name().lower() == 'python.exe' and Path(child.cwd()).resolve() == cwd:
                    selected[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policies', type=Path, default=Path('configs/local_goal_wall_comparison_20261108.json'))
    p.add_argument('--reserved-cpus', type=int, default=4)
    p.add_argument('--report', type=Path, default=Path('research/LOCAL_GOAL_RUNTIME_RESERVED.md'))
    p.add_argument('--wall-module', choices=['src.local_goal.wall', 'src.local_goal.chain_wall'],
                   default='src.local_goal.wall')
    args = p.parse_args()
    assert 1 < args.reserved_cpus < psutil.cpu_count()
    args.output.mkdir(parents=True, exist_ok=False)
    reserved = set(range(args.reserved_cpus))
    changes = []
    scope = dict(started_at=datetime.now(timezone.utc).isoformat(), reserved_cpus=sorted(reserved),
        logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
        policies_sha256=sha(args.policies), changes=changes,
        other_projects_modified=False, prior_wall_run_preserved=True,
        comparison_scope='CPU resource isolation; policies, sensing, safety checks and wall executor unchanged')
    path = args.output/'resource_isolation.json'
    save(path, scope)
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        for process in owned_processes().values():
            try:
                old = process.cpu_affinity()
                new = [cpu for cpu in old if cpu not in reserved]
                if new == old:
                    continue
                assert new, f'No nonreserved CPU for owned PID {process.pid}'
                identity = dict(pid=process.pid, created_at=process.create_time(), command=process.cmdline(),
                    original=old, isolated=new, restored=False)
                changes.append(identity)
                save(path, scope)
                process.cpu_affinity(new)
            except psutil.NoSuchProcess:
                continue
        command = [sys.executable, '-X', 'utf8', '-u', '-m', args.wall_module,
            '--policies', str(args.policies), '--output', str(args.output/'wall'),
            '--exact-cache', '--prepare-viewpoints', '--cpu-offset', '0', '--cpu-count', str(args.reserved_cpus)]
        scope.update(command=command, status='running', available_memory_gb=psutil.virtual_memory().available/2**30)
        child = subprocess.Popen(command, creationflags=flags)
        scope['wall_pid'] = child.pid
        save(path, scope)
        print(dict(wall_pid=child.pid, isolated_project_processes=len(changes), reserved_cpus=sorted(reserved)), flush=True)
        code = child.wait()
        assert code == 0, f'Wall experiment exited with {code}'
        assert read(args.output/'wall/completed.json')['complete_grid']
        analysis = [sys.executable, '-X', 'utf8', '-u', '-m', 'src.local_goal.runtime',
            '--run', str(args.output/'wall'), '--report', str(args.report)]
        subprocess.run(analysis, check=True, creationflags=flags)
        scope.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(),
            runtime_sha256=sha(args.output/'wall/runtime.json'))
    finally:
        for change in changes:
            try:
                process = psutil.Process(change['pid'])
                if process.create_time() != change['created_at']:
                    change['restore_status'] = 'pid_reused_left_untouched'
                    continue
                assert Path(process.cwd()).resolve() == Path.cwd().resolve()
                process.cpu_affinity(change['original'])
                change.update(restored=True, restore_status='restored')
            except psutil.NoSuchProcess:
                change['restore_status'] = 'process_finished'
        scope['restore_completed_at'] = datetime.now(timezone.utc).isoformat()
        scope['all_surviving_affinities_restored'] = all(r['restored'] or r.get('restore_status') == 'process_finished' for r in changes)
        save(path, scope)
    save(args.output/'completed.json', dict(complete=True, wall_episodes=read(args.output/'wall/completed.json')['episodes'],
        policy_updates=0, all_surviving_affinities_restored=scope['all_surviving_affinities_restored'],
        isolation_receipt_sha256=sha(path), original_wall_kept=True))
    print(dict(complete=True, affinities_restored=scope['all_surviving_affinities_restored']), flush=True)


if __name__ == '__main__':
    main()
