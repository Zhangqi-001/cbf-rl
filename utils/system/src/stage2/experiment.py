"""Reproducible paired CPU experiments; frozen test seeds are rejected."""
import argparse
import copy
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
from src.unstructured_v1.env import OcclusionEnv
from src.unstructured_v1.geometry import circle_rectangle_gap
from .safety import VehicleFilter, SCALE
from .navigation import RouteFollower, DynamicWindow


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def make_config(path):
    cfg = json.loads(Path('configs/unstructured_v1.json').read_text(encoding='utf-8'))
    cfg.update(version='stage2_predictive_v1', backup_horizon=2., proximal_weight=1.,
               max_steps=350, forecast_times=[.2, .5, .8],
               experiment_scope='diagnostic_development_only_no_training',
               frozen_test_executed=False)
    cases = []
    for i in range(6):
        seed = 2 * (600 + 3 * i)
        cases.append(dict(id=f'static_{i}', seed=seed, category='irregular_static', layout=seed // 2))
    for family, layouts in [(1, [610, 613, 616, 619, 622]), (2, [511, 614, 617, 620])]:
        for layout in layouts:
            for present in [0, 1]:
                cases.append(dict(id=f'f{family}_{layout}_{"target" if present else "empty"}',
                                  seed=2 * layout + present, layout=layout,
                                  category=('narrow_' if family == 2 else '') + ('hidden_reveal' if present else 'empty_occlusion')))
    cfg['cases'] = cases
    save_json(path, cfg)


class DiagnosticEnv(OcclusionEnv):
    def observe(self):
        self.belief.transition(self.tick)
        before = self.belief.active.copy()
        detected_before = self.belief.detected_ever
        self.pre_observation = copy.copy(self.belief)
        self.pre_observation.active = before
        obs = super().observe()
        self.update['first_detection'] = bool(self.belief.detected_ever and not detected_before)
        return obs


def normalized(u, cfg):
    return np.array([2 * (u[0] - cfg['amin']) / (cfg['amax'] - cfg['amin']) - 1,
                     u[1] / cfg['kmax']])


def episode(cfg, case, method, out):
    seed = case['seed']
    assert not 20000 <= seed <= 20023, 'Frozen test must not be run'
    start = time.perf_counter()
    env = DiagnosticEnv(cfg, 'mechanism', 'sac_naive_occlusion', record=False)
    obs, _ = env.reset(seed=seed, options={'case_seed': seed})
    mode = 'visible' if method == 'route_visible' else 'naive' if method == 'route_naive' else 'candidate_v0' if method.endswith('candidate_v0') else 'candidate_v1'
    env.safety = VehicleFilter(cfg, mode)
    navigator = DynamicWindow(cfg, env.legal()) if method.startswith('dwa_') else RouteFollower(cfg, env.legal())
    initialization = time.perf_counter() - start
    trace, keyframes, actions, online, statuses = [], [], [], [], []
    first_key_reveal = False
    distance = 0.
    rate_errors = 0
    path = Path(out) / 'traces' / f'{case["id"]}_{method}.jsonl.gz'
    path.parent.mkdir(exist_ok=True)
    previous_A = None
    for step in range(cfg['max_steps']):
        tick_start = time.perf_counter()
        state, previous = env.ego.copy(), env.prev_u.copy()
        decision_update = dict(env.update)
        nominal = navigator.act(env.legal())
        obs, reward, terminated, truncated, info = env.step(normalized(nominal, cfg))
        elapsed = 1000 * (time.perf_counter() - tick_start)
        online.append(elapsed)
        action = np.array(info['executed_action'])
        actions.append(action)
        statuses.append(info)
        distance += float(np.linalg.norm(env.ego[:2] - state[:2]))
        rate_errors += int(np.any(np.abs(action - previous) > np.array([cfg['a_rate'], cfg['k_rate']]) * cfg['dt'] + 1e-7))
        row = dict(t=step * cfg['dt'], state=state.tolist(), state_after=env.ego.tolist(),
                   nominal=nominal.tolist(), action=action.tolist(), update=decision_update,
                   next_update=dict(env.update), target_evaluator=env.target.tolist() if env.hidden_exists else None,
                   online_ms=elapsed, truth_covered=bool(info['truth_covered']),
                   collision=bool(info['collision']), **env.safety.detail)
        event = env.update.get('first_detection', False) or env.update['removed'] >= max(3, .1 * env.update['old_count'])
        if event and (len(keyframes) < 12 or env.update.get('first_detection', False) and not first_key_reveal):
            # Diagnostics run outside the measured online pipeline. Both matrices
            # are evaluated at the same post-step state and same fixed control.
            diag_start = time.perf_counter()
            after = VehicleFilter(cfg, mode)
            before = VehicleFilter(cfg, mode)
            before.prepare(env.pre_observation, env.map)
            after.prepare(env.belief, env.map)
            jb, lb, _, hb = before.constraints(env.ego, action)
            ja, la, _, ha = after.constraints(env.ego, action)
            keyframes.append(dict(t=(step + 1) * cfg['dt'], state=env.ego.tolist(),
                                  update=dict(env.update), A_before=jb.tolist(), lower_before=lb.tolist(),
                                  A_after=ja.tolist(), lower_after=la.tolist(), h_before=hb.tolist(), h_after=ha.tolist(),
                                  support_before=env.pre_observation.future(0.).tolist(),
                                  support_after=env.belief.future(0.).tolist(),
                                  diagnostic_ms=1000 * (time.perf_counter() - diag_start)))
            first_key_reveal |= env.update.get('first_detection', False)
        trace.append(row)
        previous_A = row['A']
        if terminated or truncated:
            break
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for row in trace:
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    kpath = Path(out) / 'keyframes'
    kpath.mkdir(exist_ok=True)
    with gzip.open(kpath / f'{case["id"]}_{method}.json.gz', 'wt', encoding='utf-8') as f:
        json.dump(dict(polygons=[p.tolist() for p in env.map.polygons], goal=env.goal.tolist(), frames=keyframes), f)
    actions = np.array(actions)
    # Include the change from the initial zero input in all TV metrics.
    changes = np.diff(np.r_[np.zeros((1, 2)), actions], axis=0)
    result = dict(case_id=case['id'], seed=seed, layout=case['layout'], category=case['category'], method=method,
                  hidden_exists=bool(env.hidden_exists), success=bool(info['goal']), collision=bool(info['collision']),
                  timeout=bool(info['timeout']), steps=len(trace), elapsed_sim_s=len(trace) * cfg['dt'],
                  travel_time_s=len(trace) * cfg['dt'] if info['goal'] else '',
                  path_length=distance, waiting_s=info['waiting_time'], stall_steps=sum(s['stalled'] for s in statuses),
                  tv_acceleration=float(np.abs(changes[:, 0]).sum()), tv_curvature=float(np.abs(changes[:, 1]).sum()),
                  tv_normalized=float(np.linalg.norm(changes / SCALE, axis=1).sum()),
                  mean_intervention=float(np.mean([s['intervention'] for s in statuses])),
                  backup_steps=sum(s['backup_used'] for s in statuses), recovery_failure_steps=sum(s['backup_failure'] for s in statuses),
                  qp_infeasible_steps=sum(s['qp_infeasible'] for s in statuses),
                  qp_numerical_failure_steps=sum(s['qp_numerical_failure'] for s in statuses),
                  rate_violation_steps=rate_errors, truth_exclusions=sum(not s['truth_covered'] for s in statuses),
                  min_dynamic_gap=env.min_gap if env.hidden_exists else '', first_reveal_s=env.first_reveal,
                  reveal_action_jump=float(np.linalg.norm(changes[min(len(changes)-1, round(env.first_reveal / cfg['dt']))] / SCALE)) if env.first_reveal is not None else '',
                  mean_online_ms=float(np.mean(online)), p95_online_ms=float(np.percentile(online, 95)),
                  mean_safety_ms=float(np.mean([s['safety_compute_ms'] for s in statuses])),
                  initialization_s=initialization, wall_s=time.perf_counter() - start)
    env.close()
    return result


def proc_sample():
    """All visible process CPU counters; never signals or changes other jobs."""
    values = {}
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            text = p.read_text()
            fields = text[text.rfind(')') + 2:].split()
            values[int(p.parent.name)] = (int(fields[1]), int(fields[11]) + int(fields[12]))
        except (OSError, ValueError, IndexError):
            pass
    return values


def run(args):
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'rows').mkdir()
    (out / 'source').mkdir()
    hashes = {}
    for root in [Path('src/stage2'), Path('src/unstructured_v1')]:
        for p in root.glob('*.py'):
            target = out / 'source' / root.name / p.name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(p, target)
            hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    save_json(out / 'config.json', cfg)
    save_json(out / 'provenance.json', dict(command=sys.argv, python=sys.version,
              numpy=np.__version__, source_sha256=hashes, cpu_only=True,
              gradient_updates=0, protected_test_executed=False, pid=os.getpid()))
    (out / 'runner.pid').write_text(str(os.getpid()))
    cases = [c for c in cfg['cases'] if not args.cases or c['id'] in args.cases]
    tasks = [(cfg, case, method, str(out)) for case in cases for method in args.methods]
    active, rows = {}, []
    start = time.perf_counter()
    previous_sample, last_sample = proc_sample(), time.monotonic()
    target = min(args.workers, 16)
    executor = ProcessPoolExecutor(max_workers=target)
    index = 0
    try:
        while index < len(tasks) or active:
            while index < len(tasks) and len(active) < target:
                task = tasks[index]
                active[executor.submit(episode, *task)] = (task[1]['id'], task[2])
                index += 1
            finished, _ = wait(active, timeout=3, return_when=FIRST_COMPLETED)
            for future in finished:
                ident = active.pop(future)
                row = future.result()
                rows.append(row)
                save_json(out / 'rows' / f'{ident[0]}_{ident[1]}.json', row)
                print(json.dumps(row, allow_nan=False), flush=True)
                with (out / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(sorted(rows, key=lambda z: (z['case_id'], z['method'])))
            now = time.monotonic()
            if now - last_sample >= 5:
                current = proc_sample()
                own = {os.getpid(), *executor._processes.keys()}
                ticks = os.sysconf('SC_CLK_TCK')
                other_cores = sum(max(0, stat[1] - previous_sample.get(pid, stat)[1])
                                  for pid, stat in current.items() if pid not in own) / ticks / (now - last_sample)
                # Reserve at least six of the 22 quota cores, and three cores
                # beyond measured demand when other workloads become busier.
                target = min(args.workers, 16, max(1, int(22 - max(6, other_cores + 3))))
                sample = dict(wall_s=time.perf_counter()-start, other_cpu_cores=other_cores,
                              target_workers=target, active_workers=len(active), complete=len(rows),
                              loadavg=os.getloadavg(), memory_current=Path('/sys/fs/cgroup/memory.current').read_text().strip())
                with (out / 'resources.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(sample) + '\n')
                previous_sample, last_sample = current, now
            save_json(out / 'progress.json', dict(completed=len(rows), total=len(tasks), active=len(active),
                                                target_workers=target, wall_s=time.perf_counter()-start))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    save_json(out / 'finished.json', dict(completed=len(rows), total=len(tasks), wall_s=time.perf_counter()-start,
                                         cpu_only=True, training=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/stage2.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--methods', nargs='+', default=['route_visible', 'route_naive', 'route_candidate_v0', 'dwa_candidate_v0'])
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--make-config', action='store_true')
    a = parser.parse_args()
    if a.make_config:
        make_config(a.config)
    else:
        if a.output is None:
            parser.error('--output required')
        if sys.platform != 'win32':
            os.nice(10)
        run(a)


if __name__ == '__main__':
    main()
