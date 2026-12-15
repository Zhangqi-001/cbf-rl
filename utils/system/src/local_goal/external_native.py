"""Zero-shot MetaDrive transfer with native sensors and native vehicle physics.

Unavailable graph-belief inputs are declared constants. The common native
range-braking adapter is not the Stage3E recovery executor or a certificate.
No surrounding-object state, future traffic state, or training is used.
"""
import argparse
from collections import deque
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np

from .common import ROOT, CONFIG, setup, read, save, sha, csv_write, load_base


def initialize_engine():
    # The project already has native simulator wheels in its isolated venv.
    # Append them after the active GPU runtime, retaining its NumPy/PyTorch.
    native_packages = Path('environments/local_metadrive/Lib/site-packages').resolve()
    if native_packages.exists():
        sys.path.append(str(native_packages))
    sys.path.insert(0, str(Path('third_party/metadrive').resolve()))
    from panda3d.core import loadPrcFileData
    loadPrcFileData('local_goal_transfer', 'window-type none\naudio-library-name null\nnotify-level error')
    import metadrive.pull_asset as pull
    def no_download(*args, **kwargs):
        raise RuntimeError('Automatic downloads disabled; use the existing project assets.')
    pull.pull_asset = no_download
    from metadrive import MetaDriveEnv
    return MetaDriveEnv


class SensorBridge:
    """Fixed dimensional bridge, not a reconstructed hidden occupancy belief."""
    def __init__(self, env, horizon):
        self.env, self.horizon = env, horizon
        agent = env.agent
        self.origin = np.asarray(agent.position, float).copy()
        self.heading = float(agent.heading_theta)
        self.scale = float(agent.LENGTH) / 1.4
        self.vmax = 2.0 * self.scale
        self.previous_physical = np.zeros(2)
        self.previous_native = np.zeros(2)
        self.previous_request = np.zeros(2)
        self.last_ms = 0.
        self.last_override = False
        self.queue = deque([dict(action=[0., 0.], request=[0., 0.], origin=-2),
                            dict(action=[0., 0.], request=[0., 0.], origin=-1)])

    def state(self):
        a = self.env.agent
        heading = float(a.heading_theta)
        speed = float(a.speed_km_h) / 3.6
        return a, heading, speed

    def sense(self, tick):
        a, heading, speed = self.state()
        sensor = self.env.engine.get_sensor('lidar')
        # Broad-phase objects returned here are discarded, never policy inputs.
        cloud, _ = sensor.perceive(a, self.env.engine.physics_world.dynamic_world, 32, 10*self.scale)
        native = np.asarray(cloud, float)
        scan = np.roll(native, 16)
        assert scan.shape == (32,) and np.isfinite(scan).all()
        lane = a.navigation.current_ref_lanes[0]
        longitude, _ = lane.local_coordinates(a.position)
        waypoint = np.asarray(lane.position(min(lane.length, longitude+3*self.scale), 0), float)
        if lane.length-longitude < self.scale and a.navigation.next_ref_lanes:
            waypoint = np.asarray(a.navigation.next_ref_lanes[0].position(2*self.scale, 0), float)
        delta = waypoint-np.asarray(a.position)
        body = np.array([np.cos(heading)*delta[0]+np.sin(heading)*delta[1],
                         -np.sin(heading)*delta[0]+np.cos(heading)*delta[1]])/self.scale
        rel = (np.asarray(a.position)-self.origin)/self.scale
        pos = np.array([2+np.cos(self.heading)*rel[0]+np.sin(self.heading)*rel[1],
                        8-np.sin(self.heading)*rel[0]+np.cos(self.heading)*rel[1]])
        yaw = heading-self.heading
        phi = np.arctan2(body[1], body[0])
        # Map-route geometry and odometry are available; hidden support is not.
        tail = np.array([pos[0]/11-1, pos[1]/8-1, np.cos(yaw), np.sin(yaw), speed/self.vmax,
            np.cos(phi), np.sin(phi), min(1., np.linalg.norm(body)/22),
            self.previous_physical[0]/2, self.previous_physical[1]/.65,
            0., 0., float(self.last_override), 0., 0.])
        common = np.r_[body/3., min(1., (lane.length-longitude)/self.scale/35),
                       self.previous_request, float(self.last_override), 0.]
        observation = np.r_[scan, np.zeros(12), tail, common, np.zeros(6)]
        assert observation.shape == (72,)
        # Causal queued requests and a kinematic estimate for two committed ticks.
        prefix = np.array([q['physical'] if 'physical' in q else [0., 0.] for q in self.queue])
        duration = .2
        ds = speed/self.scale*duration+.5*prefix[:, 0].mean()*duration**2
        da = ds*prefix[:, 1].mean()
        queue = np.r_[prefix.ravel()/[3.5, 1.3, 3.5, 1.3],
            [ds, 0., np.sin(da), np.cos(da), speed/self.vmax],
            self.previous_physical/[3.5, 1.3],
            self.previous_physical/[3.5, 1.3],
            [.2, float(self.last_override), 0., 0., 0., .2,
             min(1., self.last_ms/300), min(1., self.last_ms/100), .2, 0., tick/self.horizon]]
        assert queue.shape == (24,)
        return np.clip(np.r_[observation, queue], -1, 1).astype(np.float32), native, body

    def control(self, request, cloud, tick):
        a, _, speed = self.state()
        desired_speed = (float(request[0])+1)*self.vmax/2
        curvature = float(request[1])*.65/self.scale
        # Conservative visible-range braking, common to all transferred policies.
        angles = np.arange(32)*2*np.pi/32
        forward = np.cos(angles) > np.cos(np.pi/8)
        clearance = float(cloud[forward].min()*10*self.scale-a.LENGTH/2-.4)
        speed_cap = np.sqrt(2*3.0*max(0., clearance))
        safe_speed = min(desired_speed, speed_cap)
        override = bool(safe_speed < desired_speed-1e-8)
        steering = np.arctan(float(a.LENGTH)*.6*curvature)/np.deg2rad(float(a.max_steering))
        throttle = .35*(safe_speed-speed)
        native = np.clip([steering, throttle], -1, 1)
        native = np.clip(native, self.previous_native-[.15, .6], self.previous_native+[.15, .6])
        physical = np.array([np.clip(1.8*(safe_speed-speed)/self.scale, -2, 1.5), curvature*self.scale])
        self.queue.append(dict(action=native.tolist(), physical=physical.tolist(), request=request.tolist(), origin=tick))
        applied = self.queue.popleft()
        self.previous_native = np.asarray(native)
        self.previous_physical = np.asarray(applied.get('physical', [0., 0.]))
        self.previous_request = request.copy()
        self.last_override = override
        return applied, native, override, clearance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policies', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed-start', type=int, default=194700)
    parser.add_argument('--horizon', type=int, default=600)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-offset', type=int, default=16)
    parser.add_argument('--cpu-count', type=int, default=6)
    parser.add_argument('--development-smoke', action='store_true')
    args = parser.parse_args()
    setup(True)
    import psutil
    psutil.Process().cpu_affinity(list(range(args.cpu_offset, args.cpu_offset+args.cpu_count)))
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    specs = read(args.policies)
    assert specs and all(s['kind'] in ['residual', 'frozen', 'pure_pursuit'] for s in specs.values())
    assert args.development_smoke or args.episodes >= 100
    config = dict(use_render=False, map=3, num_scenarios=args.episodes, start_seed=args.seed_start,
        horizon=args.horizon, manual_control=False, traffic_density=.15, accident_prob=.1,
        random_lane_width=True, random_lane_num=True, log_level=50,
        vehicle_config=dict(lidar=dict(num_lasers=32, distance=40, num_others=0), enable_reverse=False))
    definition = dict(config=config, policies={k: dict(v, checkpoint_sha256=sha(v['checkpoint'])
        if v.get('checkpoint') else None) for k, v in specs.items()},
        seeds=list(range(args.seed_start, args.seed_start+args.episodes)),
        frozen_base_checkpoint=read(CONFIG)['stage3c_checkpoint'],
        frozen_base_sha256=sha(read(CONFIG)['stage3c_checkpoint']),
        development_smoke=args.development_smoke, policy_updates=0,
        bridge_source_sha256=sha(__file__),
        protocol='fixed zero-shot native-road sensor/actuation bridge; two-tick native command queue',
        unavailable_features='12 hidden-occupancy summary + 6 recovery availability + support/detection slots are fixed zeros',
        safety_layer='common native visible-range braking; not original Stage3E or persistent certificate',
        physics='native MetaDrive Bullet vehicle, traffic, crash and termination',
        truth_inputs=False, broad_phase_objects_used_as_features=False,
        scientific_scope='external zero-shot sensor/actuation transfer; no claim of identical internal recovery dynamics')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'definition.json').exists():
        assert read(args.output/'definition.json') == definition
    else:
        save(args.output/'definition.json', definition)
    (args.output/'rows').mkdir(exist_ok=True)
    (args.output/'traces').mkdir(exist_ok=True)
    factory = initialize_engine()
    base = load_base('cuda')
    for name, spec in specs.items():
        model = SAC.load(spec['checkpoint'], device='cuda') if spec['kind'] == 'residual' else None
        if model is not None:
            assert model.num_timesteps == spec['physical_steps'] and model.seed == spec['seed']
        env = factory(config)
        try:
            for seed in definition['seeds']:
                rowfile = args.output/'rows'/f'{seed}_{name}.json'
                if rowfile.exists():
                    continue
                began = time.perf_counter()
                env.reset(seed=seed)
                bridge = SensorBridge(env, args.horizon)
                inference, norms = [], []
                residual = np.zeros(2)
                override_count = 0
                trace = args.output/'traces'/f'{seed}_{name}.jsonl.gz'
                with gzip.open(trace, 'wt', encoding='utf-8') as stream:
                    for tick in range(args.horizon):
                        started = time.perf_counter()
                        x, cloud, body = bridge.sense(tick)
                        if spec['kind'] == 'pure_pursuit':
                            curvature = 2*body[1]/max(.2, body@body)
                            request = np.array([.6, np.clip(curvature/.65, -1, 1)])
                        else:
                            if model is not None and tick % 12 == 0:
                                residual = model.predict(x, deterministic=True)[0]
                            request = np.clip(base.predict(x[:72], deterministic=True)[0]+.5*residual, -1, 1)
                        applied, nominal, override, clearance = bridge.control(request, cloud, tick)
                        bridge.last_ms = 1000*(time.perf_counter()-started)
                        inference.append(bridge.last_ms)
                        before = np.asarray(env.agent.position).copy()
                        _, reward, terminated, truncated, info = env.step(applied['action'])
                        position = np.asarray(env.agent.position)
                        assert np.isfinite(np.r_[x, request, nominal, applied['action'], position, reward]).all()
                        override_count += int(override)
                        norms.append(float(np.linalg.norm(position-before)))
                        record = dict(tick=tick, time_s=(tick+1)*.1, features=x.tolist(),
                            range_scan=cloud.tolist(), request=request.tolist(), queued_action=nominal.tolist(),
                            applied=applied, position=position.tolist(), speed_km_h=float(env.agent.speed_km_h),
                            measured_chain_ms=bridge.last_ms, visible_range_override=override,
                            forward_clearance_m=clearance, terminated=bool(terminated), truncated=bool(truncated),
                            crash=bool(info.get('crash', False)), out_of_road=bool(info.get('out_of_road', False)))
                        stream.write(json.dumps(record)+'\n')
                        if terminated or truncated:
                            break
                row = dict(method=name, seed=seed, steps=tick+1, valid=tick >= 0,
                    success=bool(info.get('arrive_dest', False)), geometric_contact=bool(info.get('crash', False)),
                    out_of_road=bool(info.get('out_of_road', False)),
                    timeout=bool(info.get('max_step', False) or (tick+1 == args.horizon and not terminated)),
                    terminated=bool(terminated), truncated=bool(truncated), policy_updates=0,
                    route_completion=float(info.get('route_completion', 0)),
                    actual_travelled_m=float(sum(norms)), range_overrides=override_count,
                    measured_chain_p95_ms=float(np.percentile(inference, 95)),
                    measured_chain_p99_ms=float(np.percentile(inference, 99)),
                    wall_s=time.perf_counter()-began, trace=trace.as_posix(),
                    checkpoint_sha256=definition['policies'][name]['checkpoint_sha256'],
                    frozen_base_sha256=definition['frozen_base_sha256'],
                    engine='MetaDrive native Bullet', original_stage3e_executor=False,
                    persistent_certificate_claimed=False, development_smoke=args.development_smoke)
                save(rowfile, row)
                print(json.dumps(row), flush=True)
                save(args.output/'status.json', dict(completed=len(list((args.output/'rows').glob('*.json'))),
                    expected=args.episodes*len(specs)))
        finally:
            env.close()
    rows = [read(p) for p in sorted((args.output/'rows').glob('*.json'))]
    csv_write(args.output/'summary.csv', rows)
    counts = {name: dict(episodes=sum(r['method'] == name for r in rows),
        success=sum(r['success'] for r in rows if r['method'] == name),
        geometric_contact=sum(r['geometric_contact'] for r in rows if r['method'] == name),
        out_of_road=sum(r['out_of_road'] for r in rows if r['method'] == name),
        timeout=sum(r['timeout'] for r in rows if r['method'] == name)) for name in specs}
    save(args.output/'completed.json', dict(episodes=len(rows), methods=counts,
        valid_closed_loop_policy_episodes=sum(r['valid'] for r in rows) if not args.development_smoke else 0,
        complete_grid=len(rows) == args.episodes*len(specs), policy_updates=0,
        scope=definition['scientific_scope'], original_stage3e_executor=False))


if __name__ == '__main__':
    main()
