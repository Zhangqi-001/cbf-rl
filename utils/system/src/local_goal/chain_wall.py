"""Instrument the unchanged asynchronous wall executor from sensing to dispatch.

All timestamps are real perf_counter values. This module adds observation and
request records; it does not change the controller, deadlines or safety tests.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import time

import numpy as np

from . import wall
from .common import CONFIG, csv_write, read, save, sha
from src.stage3e.env import ExecutionEnv


OUTPUT = None


class TimedPlanner(wall.LocalWallPlanner):
    def submit(self, packet, wall_start):
        tick = int(packet['tick'])
        sense = self.owner.last_sense.copy()
        assert sense['tick'] == tick
        self.owner.requests[tick] = dict(origin_tick=tick, apply_tick=int(packet['apply_tick']),
            **{k: v for k, v in sense.items() if k != 'tick'},
            submit_begin_s=time.perf_counter(), status='in_flight')
        elapsed = super().submit(packet, wall_start)
        self.owner.requests[tick]['submit_done_s'] = time.perf_counter()
        return elapsed


class TimedEnv(wall.LocalWallEnv):
    def __init__(self, cfg, method):
        self.requests = {}
        self.last_sense = None
        self.examining = None
        super().__init__(cfg, method)
        # LocalWallEnv creates the planner before the clock starts. Reuse that
        # same process and pipe, adding only this submit-time hook.
        self.planner.__class__ = TimedPlanner

    def observe(self):
        began = time.perf_counter()
        observation = super().observe()
        self.last_sense = dict(tick=int(self.tick), observation_begin_s=began,
                               observation_done_s=time.perf_counter())
        return observation

    def receive_event(self, wait=False, timeout=0.):
        count = len(self.jobs)
        super().receive_event(wait, timeout)
        if len(self.jobs) == count:
            return
        job = self.jobs[-1]
        request = self.requests[job['origin_tick']]
        request.update(worker_started_s=job['worker_started_abs_s'],
            worker_completed_s=job['worker_completed_abs_s'],
            parent_received_s=job['parent_received_abs_s'],
            worker_compute_ms=job['compute_ms'], planner_roundtrip_ms=job['roundtrip_ms'])
        if wait:
            request['status'] = 'discarded_after_episode'
        else:
            self.examining = self.pending
            request['status'] = 'received_pending_validation'

    def decide(self, obs):
        began = time.perf_counter()
        control, timing = super().decide(obs)
        done = time.perf_counter()
        result = self.examining
        if result is not None and self.pending is None:
            # A skipped cycle retains pending; only the original executor's
            # consumption of this result closes its validation span.
            request = self.requests[int(result['observation_tick'])]
            request.update(validation_tick=int(self.tick), validation_cycle_begin_s=began,
                validation_dispatch_done_s=timing['actual_dispatch_abs_s'],
                validation_cycle_done_s=done, accepted=bool(timing['planner_accepted']),
                status='accepted' if timing['planner_accepted'] else 'rejected',
                stale_rejected=bool(timing['stale_rejected']),
                incompatible_rejected=bool(timing.get('incompatible_rejected', False)),
                switch_failure=bool(timing.get('switch_failure', False)),
                executor_deadline_miss=bool(timing['executor_deadline_miss']),
                reception_cycle_feedback_ms=timing['feedback_compute_ms'],
                reception_cycle_recheck_ms=timing.get('recheck_ms', 0.))
            self.examining = None
        if timing['planner_launched']:
            self.requests[int(self.tick)].update(origin_cycle_begin_s=began,
                origin_dispatch_done_s=timing['actual_dispatch_abs_s'],
                origin_cycle_feedback_ms=timing['feedback_compute_ms'])
        timing.update(instrumented_cycle_begin_s=began, instrumented_cycle_done_s=done)
        return control, timing

    def advance(self, control):
        # These are the same wait and advance calls as WallEnv.advance. The
        # timestamp is at the numerical plant-integration entry, after waiting.
        remaining = self.wall_started + (self.tick + 1)*self.cfg['dt'] - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        applied_s = time.perf_counter()
        meta = self.last_applied_meta or {}
        if meta.get('source') == 'planner':
            request = self.requests.get(int(meta['origin_tick']))
            if request is not None and request.get('accepted') and 'first_plant_interval_s' not in request:
                request.update(first_plant_interval_s=applied_s, first_plant_tick=int(self.tick),
                    first_plant_control=np.asarray(control).tolist())
        return ExecutionEnv.advance(self, control)

    def close(self):
        if self.last_sense is not None:
            case = next(c for c in self.cfg['development_cases'] if c['seed'] == self.case_seed)
            path = OUTPUT/'chains'/f'{case["id"]}_{self.learning_variant}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            save(path, dict(case_id=case['id'], method=self.learning_variant,
                requests=list(self.requests.values()), policy_updates=0,
                controller_modified=False, actual_hardware_actuation_measured=False))
        super().close()


def analyze(folder):
    assert read(folder/'completed.json')['complete_grid']
    rows, samples, statuses, sources = [], defaultdict(list), defaultdict(lambda: defaultdict(int)), {}
    chain_paths = sorted((folder/'chains').glob('*.json'))
    assert len(chain_paths) == read(folder/'completed.json')['episodes']
    for path in chain_paths:
        data = read(path)
        sources[path.as_posix()] = sha(path)
        saved_row = read(folder/'rows'/path.name)
        sources[(folder/'rows'/path.name).as_posix()] = sha(folder/'rows'/path.name)
        sources[Path(saved_row['trace']).as_posix()] = sha(Path(saved_row['trace']))
        with gzip.open(saved_row['trace'], 'rt', encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream]
        for request in data['requests']:
            r = dict(case_id=data['case_id'], method=data['method'], **request)
            statuses[r['method']][r['status']] += 1
            if 'first_plant_interval_s' in r:
                step = records[r['first_plant_tick']]
                assert step['applied_meta']['origin_tick'] == r['origin_tick']
                assert step['applied_meta']['source'] == 'planner'
                assert np.allclose(step['physical_input'], r['first_plant_control'], rtol=0., atol=1e-12)
                r['first_effective_input_ready_s'] = step['timing']['instrumented_cycle_done_s']
                assert r['first_effective_input_ready_s'] <= r['first_plant_interval_s']
                r['application_outcome'] = 'effective_input_returned_and_numerically_integrated'
            else:
                r['application_outcome'] = 'accepted_without_application' if r.get('accepted') else r['status']
            if 'validation_dispatch_done_s' in r:
                order = [r[k] for k in ['observation_begin_s', 'observation_done_s', 'submit_begin_s',
                    'worker_started_s', 'worker_completed_s', 'parent_received_s', 'validation_dispatch_done_s']]
                assert np.isfinite(order).all() and np.all(np.diff(order) >= 0), r
                for name, first, last in [
                    ('sensor_to_validation_ms', 'observation_begin_s', 'validation_dispatch_done_s'),
                    ('sensor_completion_to_validation_ms', 'observation_done_s', 'validation_dispatch_done_s'),
                    ('reception_to_validation_ms', 'parent_received_s', 'validation_dispatch_done_s'),
                    ('observation_compute_ms', 'observation_begin_s', 'observation_done_s'),
                    ('sensor_to_effective_input_ready_ms', 'observation_begin_s', 'first_effective_input_ready_s'),
                    ('sensor_to_first_plant_interval_ms', 'observation_begin_s', 'first_plant_interval_s')]:
                    if last in r:
                        r[name] = 1000*(r[last]-r[first])
                        assert r[name] >= 0
                        samples[(r['method'], name)].append(r[name])
            rows.append(r)
    metrics = []
    for (method, name), sample in sorted(samples.items()):
        metrics.append(dict(method=method, measurement=name, n=len(sample),
            mean_ms=float(np.mean(sample)), p95_ms=float(np.percentile(sample, 95)),
            p99_ms=float(np.percentile(sample, 99)), over100_rate=float(np.mean(np.asarray(sample)>100))))
    csv_write(folder/'request_spans.csv', rows)
    csv_write(folder/'request_span_metrics.csv', metrics)
    source_snapshot = folder/f'analysis_source_{sha(Path(__file__))[:12]}.py'
    if not source_snapshot.exists():
        shutil.copy2(__file__, source_snapshot)
    save(folder/'request_span_metrics.json', dict(measurements=metrics, request_statuses=dict(statuses),
        sources=sources, all_launched_requests_accounted=True,
        measurement_instrumentation_sha256=sha(folder/'instrumentation.json'),
        analysis_source_sha256=sha(Path(__file__)),analysis_source_snapshot=source_snapshot.as_posix(),
        accepted_without_application={m:sum(r['method']==m and r['application_outcome']=='accepted_without_application'
            for r in rows) for m in statuses},
        effective_input_ready_verified_against_physical_trace=True,
        includes_boundary_waits=True, actual_hardware_actuation_measured=False,
        metric_scope='lawful observation computation through original result revalidation and dispatch; '
        'separate effective-input return and numerical-integration entry including committed-queue and boundary waits'))
    report = ['# 逐请求安全执行跨度实测', '',
        '在原异步墙钟执行器上，仅增加单调时钟记录。观测计算、已承诺队列、工作进程、'
        '接收、反馈备用和结果重检查保持原实现。逐请求记录包含接受、拒绝、回合结束后丢弃及仍待检查请求；'
        '分位数只对有对应终点的请求计算，未执行请求不补造执行时间。', '',
        '`sensor_to_validation_ms` 从合法观测计算开始，到结果被原执行器检查并形成派发决定，'
        '包含IPC、接收和边界等待。`sensor_to_effective_input_ready_ms` 到对应来源输入首次作为数值物理区间的有效控制返回，'
        '包含原两拍承诺队列，来源ID及实际输入逐条与物理轨迹核对。'
        '`sensor_to_first_plant_interval_ms` 到该区间的数值积分调用；原执行器在等待区间结束后才调用积分，'
        '因此它含额外的数值结算等待，不能解释为多一拍真实车辆延迟。这里没有测量真实硬件驱动或传感器采样延迟。'
        '这些完整跨度不等于工作进程纯计算，也不能用减去固定等待后的较小数值替换原实测。', '',
        '| 方法 | 测量 | 请求数 | 均值ms | P95ms | P99ms |',
        '|---|---|---:|---:|---:|---:|']
    for r in metrics:
        report.append(f"| {r['method']} | {r['measurement']} | {r['n']} | {r['mean_ms']:.3f} | "
            f"{r['p95_ms']:.3f} | {r['p99_ms']:.3f} |")
    report += ['', '请求状态：`'+str(dict(statuses))+'`。', '',
        f'原始时间戳、请求明细及摘要：`{folder.as_posix()}`。策略更新次数为0。']
    rendered = '\n'.join(report)+'\n'
    (folder/'REPORT.md').write_text(rendered, encoding='utf-8')
    if len(chain_paths) == 20:
        Path('research/LOCAL_GOAL_RUNTIME_REQUEST_SPANS.md').write_text(rendered, encoding='utf-8')
    print(dict(instrumented_episodes=len(chain_paths), launched_requests=len(rows), measurements=len(metrics)), flush=True)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path, required=True)
    args, _ = parser.parse_known_args()
    OUTPUT = args.output
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(wall.__file__), Path('src/stage4b/wall.py'),
        Path('src/stage4a_verification/evaluate.py'), Path('src/stage3e/env.py')]
    definition = dict(config_sha256=sha(CONFIG), source_hashes={p.as_posix():sha(p) for p in sources},
        control_change=False, safety_checks_removed=False, real_monotonic_clock=True)
    target = OUTPUT/'instrumentation.json'
    if target.exists():
        assert read(target) == definition
    else:
        save(target, definition)
        for source in sources:
            relative = source.resolve().relative_to(Path.cwd().resolve())
            destination = OUTPUT/'instrumentation_source'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    wall.LocalWallEnv = TimedEnv
    wall.main()
    analyze(OUTPUT)


if __name__ == '__main__':
    main()
