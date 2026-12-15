"""Report actual wall timestamps without substituting trace-driven service time."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    assert read(args.run/'completed.json')['complete_grid']
    values, outcomes, sources = defaultdict(lambda: defaultdict(list)), defaultdict(list), {}
    for path in sorted((args.run/'rows').glob('*.json')):
        row = read(path)
        outcomes[row['method']].append(row)
        sources[path.as_posix()] = sha(path)
        with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
            for line in stream:
                timing = json.loads(line)['timing']
                for key in ['wall_executor_service_ms', 'feedback_compute_ms', 'measured_observation_ms',
                            'start_lateness_ms', 'receive_ms', 'complete_chain_ms']:
                    if key in timing:
                        values[row['method']][key].append(timing[key])
        path = args.run/'events'/f'{row["case_id"]}_{row["method"]}_jobs.json'
        for job in read(path):
            for key in ['actor_ms', 'value_selection_ms', 'compute_ms', 'roundtrip_ms']:
                values[row['method']][key].append(job[key])
            values[row['method']]['safety_prediction_ms'].append(max(0., job['compute_ms']-job['total_policy_ms']))
            values[row['method']]['ipc_and_scheduling_ms'].append(max(0., job['roundtrip_ms']-job['compute_ms']))
            values[row['method']]['completion_to_receipt_ms'].append(1000*(job['parent_received_s']-job['worker_completed_s']))
    measurements, counts = [], []
    for method, metrics in sorted(values.items()):
        for key, sample in metrics.items():
            sample = np.asarray(sample)
            assert np.isfinite(sample).all()
            measurements.append(dict(method=method, measurement=key, n=len(sample),
                mean_ms=float(sample.mean()), p95_ms=float(np.percentile(sample, 95)),
                p99_ms=float(np.percentile(sample, 99)), over100_rate=float((sample>100).mean())))
        group = outcomes[method]
        steps = sum(r['steps'] for r in group)
        counts.append(dict(method=method, episodes=len(group), physical_steps=steps,
            success=sum(r['success'] for r in group), geometric_contact=sum(r['geometric_contact'] for r in group),
            timeout=sum(r['timeout'] for r in group),
            executor_deadline_misses=sum(r['executor_deadline_misses'] for r in group),
            mean_readiness_preparation_ms=float(np.mean([r.get('readiness_preparation_ms',0.) for r in group])),
            executor_deadline_miss_rate=sum(r['executor_deadline_misses'] for r in group)/steps))
    csv_write(args.run/'runtime.csv', measurements)
    save(args.run/'runtime.json', dict(outcomes=counts, measurements=measurements, sources=sources,
        all_control_intervals_retained=True, readiness_preparation_reported_separately=True,
        prepare_viewpoints=read(args.run/'definition.json').get('prepare_viewpoints',False),
        simulated_delay_trace_used=False, policy_updates=0))
    lines = ['# 本地GPU策略与异步安全执行实测', '',
        '复用原Stage3E派发、过期拒绝、区间检查和反馈备用，策略在本地CUDA推理。'
        '每次仅运行一个评价回合及其异步工作进程；其他项目/训练负载不做停止或修改。'
        '所有控制周期和超时均保留；是否在启动控制前准备视点几何以运行定义为准，准备耗时另列。'
        '运行验证目录中的回合仅作入口验证。', '',
        '| 方法 | 回合 | 成功 | 实体接触 | 超时 | 截止失败/物理步 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in counts:
        lines.append(f"| {row['method']} | {row['episodes']} | {row['success']} | {row['geometric_contact']} | "
                     f"{row['timeout']} | {row['executor_deadline_misses']}/{row['physical_steps']} |")
    lines += ['', '启动控制前的视点准备均值（ms）：' + '；'.join(
        f"{r['method']}={r['mean_readiness_preparation_ms']:.3f}" for r in counts) + '。']
    lines += ['', '| 方法 | 测量 | n | 均值ms | P95ms | P99ms |', '|---|---|---:|---:|---:|---:|']
    for row in measurements:
        lines.append(f"| {row['method']} | {row['measurement']} | {row['n']} | {row['mean_ms']:.3f} | "
                     f"{row['p95_ms']:.3f} | {row['p99_ms']:.3f} |")
    lines += ['', 'compute_ms是工作进程策略与安全预测的实际计算；roundtrip_ms还包括IPC及调度。'
        'wall_executor_service_ms包括当前周期的收包等待、观测和执行服务；'
        'complete_chain_ms将发起周期执行服务与相应规划往返相加，含边界等待，不能称作纯计算。'
        '截止失败以原执行器的实际派发判定为准；不把两种链耗时混用以宣称实时目标达标。', '',
        f'原始逐步与请求时间戳：{args.run.as_posix()}。']
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(episodes=sum(r['episodes'] for r in counts), runtime_rows=len(measurements)))


if __name__ == '__main__':
    main()
