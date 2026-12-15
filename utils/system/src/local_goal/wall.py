"""Reuse the original asynchronous executor with local frozen macro policies."""
import argparse
import multiprocessing as mp
import pickle
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from .common import CONFIG, read, save, sha, setup, csv_write, load_base
from src.stage4a.env import LearningEnv
from src.stage4a.evaluate import finish_row
from src.stage4a_verification.evaluate import extra_metrics
from src.stage4b.planner import DirectPlanner
from src.stage4b.wall import EventWallEnv, WallPlanner


def service(connection, cfg, method):
    setup(True)
    if cfg['wall_exact_cache']:
        from .exact_cache import install
        install()
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    base = load_base('cuda')
    spec = cfg['wall_policy_spec']
    model = SAC.load(spec['checkpoint'], device='cuda') if spec['kind'] == 'residual' else None
    value = None
    if spec['kind'] == 'recourse':
        from .value import load_value
        value = load_value(spec['checkpoint'], 'cuda')
    if model is not None:
        assert model.num_timesteps == spec['physical_steps'] and model.seed == spec['seed']
    residual, until, components = np.zeros(2), -1, {}

    def policy(packet, planner):
        nonlocal residual, until, components
        x = np.asarray(packet['x'], np.float32)
        began = time.perf_counter()
        if model is not None and packet['tick'] >= until:
            residual = model.predict(x, deterministic=True)[0]
            until = packet['tick'] + 12
        action = base.predict(x[:72], deterministic=True)[0]
        actor_ms = 1000 * (time.perf_counter() - began)
        value_ms = 0.
        if value is not None and packet['tick'] >= until:
            started = time.perf_counter()
            descriptors = np.asarray(value.candidate_descriptors)
            ids = np.flatnonzero((np.abs(descriptors[:, 2] - 1.) < 1e-7) &
                ((np.abs(descriptors[:, :2]).sum(1) > 1e-8) | (np.arange(len(descriptors)) == 0)))
            candidates = np.clip(2 * descriptors[ids, :2], -1, 1).astype(np.float32)
            with torch.no_grad():
                scores = value.score(torch.as_tensor(np.repeat(x[None], len(ids), axis=0), device='cuda'),
                                     torch.as_tensor(candidates, device='cuda'))
                residual = candidates[int(scores.argmax().item())]
            until = packet['tick'] + 12
            value_ms = 1000 * (time.perf_counter() - started)
        components = dict(actor_ms=actor_ms, value_selection_ms=value_ms,
                          total_policy_ms=1000 * (time.perf_counter() - began))
        return np.clip(action + .5 * residual, -1, 1)

    planner = DirectPlanner(cfg, SimpleNamespace(learning_variant=method), policy)
    connection.send(dict(ready=True))
    try:
        while True:
            packet = connection.recv()
            if packet is None:
                break
            if 'reset_seed' in packet:
                residual, until = np.zeros(2), -1
                planner.reset(packet['reset_seed'])
                connection.send(dict(reset=True))
                continue
            started = time.perf_counter()
            result = planner.solve(packet)
            result.update(worker_started_s=started, worker_completed_s=time.perf_counter(),
                          inference_components=components.copy())
            connection.send_bytes(pickle.dumps(result, protocol=5))
    finally:
        planner.close()
        connection.close()


class LocalWallPlanner(WallPlanner):
    def __init__(self, cfg, owner, method):
        self.owner = owner
        self.connection, child = mp.get_context('spawn').Pipe()
        self.process = mp.get_context('spawn').Process(target=service, args=(child, cfg, method))
        self.process.start()
        child.close()
        assert self.connection.poll(120) and self.connection.recv()['ready']
        self.inflight = self.last_result = self.request = None
        self.external_ms = 0.


class LocalWallEnv(EventWallEnv):
    def __init__(self, cfg, method):
        LearningEnv.__init__(self, cfg, method, training=False, policy=None)
        self.planner = LocalWallPlanner(cfg, self, method)
        self.wall_started = None
        self.wall_lateness_ms = self.receive_ms = self.last_submit_ms = 0.
        self.skip_cycle = False
        self.jobs, self.current_records = [], []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policies', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--exact-cache', action='store_true')
    parser.add_argument('--prepare-viewpoints',action='store_true',
                        help='Prepare the initial lawful visibility table before enabling the control clock; report startup cost separately.')
    parser.add_argument('--cpu-offset', type=int, default=0)
    parser.add_argument('--cpu-count', type=int, default=8)
    args = parser.parse_args()
    setup(True)
    import psutil
    psutil.Process().cpu_affinity(list(range(args.cpu_offset, args.cpu_offset + args.cpu_count)))
    from .scenes import install
    install()
    if args.exact_cache:
        from .exact_cache import install
        install()
    cfg, policies = read(CONFIG), read(args.policies)
    cases = [c for c in cfg['development_cases'] if c.get('layout') in [511, 620, 810005, 810011]
             and c['seed'] % 2]
    cases += [next(c for c in cfg['development_cases'] if c['category'] == 'irregular_static')]
    if args.cases:
        cases = [c for c in cases if c['id'] in args.cases]
    assert cases and all(p['kind'] in ['frozen', 'residual', 'recourse'] for p in policies.values())
    definition = dict(cases=cases, policies={m: dict(p, sha256=sha(p['checkpoint'])) for m,p in policies.items()},
        source_sha256=sha(__file__), config_sha256=sha(CONFIG), exact_cache=args.exact_cache,
        execution='unchanged Stage3E asynchronous wall executor; no exogenous delay trace',
        prepare_viewpoints=args.prepare_viewpoints,
        policy_device='local CUDA', simultaneous_evaluation_episodes=1,
        cpu_affinity=psutil.Process().cpu_affinity(), policy_updates=0)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'definition.json').exists():
        assert read(args.output / 'definition.json') == definition
    else:
        save(args.output / 'definition.json', definition)
    for sub in ['rows', 'traces', 'events']:
        (args.output / sub).mkdir(exist_ok=True)
    for method, spec in policies.items():
        for case in cases:
            target = args.output / 'rows' / f'{case["id"]}_{method}.json'
            if target.exists():
                continue
            run_cfg = dict(cfg, wall_policy_spec=spec, wall_exact_cache=args.exact_cache)
            env = LocalWallEnv(run_cfg, method)
            try:
                initial, _ = env.reset(options={'case_seed':case['seed']})
                preparation_started=time.perf_counter()
                if args.prepare_viewpoints:
                    env.safety.prepare(env.belief,env.map)
                    env.safety.initialize_lookout(env.belief,env.ego)
                preparation_ms=1000*(time.perf_counter()-preparation_started)
                env.wall_started = time.perf_counter()
                wall_epoch = time.time()
                for tick in range(cfg['max_steps']):
                    remaining = env.wall_started + tick * cfg['dt'] - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    env.wall_lateness_ms = max(0., 1000*(time.perf_counter()-env.wall_started-tick*cfg['dt']))
                    _, _, terminated, truncated, _ = env.transition()
                    env.current_records.append(env.last_record)
                    if terminated or truncated:
                        break
                wall_s = time.perf_counter()-env.wall_started
                if env.planner.inflight is not None:
                    env.receive_event(True)
                row = finish_row(env, case, method, env.current_records, args.output, initial, wall_s)
                row.update(extra_metrics(env.current_records, cfg), profile='actual_wall_clock',
                    checkpoint_sha256=sha(spec['checkpoint']), policy_updates=0,
                    readiness_preparation_ms=preparation_ms,
                    readiness_preparation_scope='initial lawful visibility preparation before the control clock; online risk checks unchanged',
                    wall_start_unix_s=wall_epoch, wall_start_monotonic_s=env.wall_started,
                    policy_device='local_cuda', persistent_certificate_claimed=False)
                save(target, row)
                save(args.output / 'events' / f'{case["id"]}_{method}_jobs.json', env.jobs)
                print({k:row[k] for k in ['case_id','method','success','geometric_contact','steps']}, flush=True)
            finally:
                env.close()
    rows = [read(p) for p in sorted((args.output/'rows').glob('*.json'))]
    csv_write(args.output/'summary.csv', rows)
    save(args.output/'completed.json', dict(episodes=len(rows), complete_grid=len(rows)==len(policies)*len(cases),
                                          policy_updates=0, mode='actual_wall_clock'))


if __name__ == '__main__':
    main()
