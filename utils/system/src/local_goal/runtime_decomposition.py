"""Partition saved request timestamps into disjoint measured durations."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import shutil

import numpy as np

from .common import csv_write, read, save, sha


SPANS = [
    ('observation', 'observation_begin_s', 'observation_done_s'),
    ('before_submission', 'observation_done_s', 'submit_begin_s'),
    ('worker_queue', 'submit_begin_s', 'worker_started_s'),
    ('worker_execution', 'worker_started_s', 'worker_completed_s'),
    ('response_wait_and_ipc', 'worker_completed_s', 'parent_received_s'),
    ('validation_after_receipt', 'parent_received_s', 'validation_dispatch_done_s'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    metric_path = args.run / 'request_span_metrics.json'
    metrics = read(metric_path)
    assert metrics['all_launched_requests_accounted']
    source = args.run / 'request_spans.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        saved = list(csv.DictReader(stream))
    samples, per_request, gaps = defaultdict(list), [], defaultdict(Counter)
    for row in saved:
        if not row.get('validation_dispatch_done_s'):
            continue
        times = {key: float(row[key]) for _, first, last in SPANS for key in [first, last]}
        values = {name: 1000 * (times[last] - times[first]) for name, first, last in SPANS}
        assert min(values.values()) >= -1e-6
        total = 1000 * (times['validation_dispatch_done_s'] - times['observation_begin_s'])
        assert abs(sum(values.values()) - total) < 1e-6
        assert abs(total - float(row['sensor_to_validation_ms'])) < 1e-6
        method = row['method']
        gap = int(row['validation_tick']) - int(row['origin_tick'])
        gaps[method][gap] += 1
        per_request.append(dict(method=method, case_id=row['case_id'], origin_tick=row['origin_tick'],
            validation_tick_gap=gap, **values, total_ms=total,
            additive_residual_ms=sum(values.values())-total))
        for name, value in [*values.items(), ('total_ms', total)]:
            samples[method, name].append(value)
    summary = []
    for (method, component), values in sorted(samples.items()):
        summary.append(dict(method=method, component=component, requests=len(values),
            mean_ms=float(np.mean(values)), min_ms=float(np.min(values)),
            p95_ms=float(np.percentile(values, 95)), p99_ms=float(np.percentile(values, 99))))
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output / 'per_request.csv', per_request)
    csv_write(args.output / 'summary.csv', summary)
    save(args.output / 'summary.json', summary)
    save(args.output / 'validation_tick_gaps.json', {m: dict(c) for m, c in gaps.items()})
    shutil.copy2(__file__, args.output / 'source.py')
    save(args.output / 'receipt.json', dict(input_csv_sha256=sha(source),
        input_metrics_sha256=sha(metric_path), source_sha256=sha(__file__),
        validated_requests=len(per_request), every_request_additive_residual_below_ms=1e-6,
        labels='response wait includes event scheduling and IPC; not pure network cost',
        new_physical_steps=0, parameters_updated=0, independent_test_loaded=False,
        scope='decomposition of the existing actual-wall-clock development measurement only'))
    marker = '## 已保存请求的时延分解'
    old = (args.report.read_text(encoding='utf-8') if args.report.exists()
           else '# 逐请求安全执行跨度分解\n')
    assert marker not in old
    if args.report.exists():
        shutil.copy2(args.report, args.output / 'report_before.md')
    lines = ['', marker, '',
        '按原始单调时钟把观测开始至重检查/派发分成六段，每条请求的分段和与完整跨度误差小于1e-6ms。'
        '下表为均值，可以相加；各段P95保存在CSV，不能把不同请求的分位数相加。', '',
        '| 方法 | 请求 | 观测ms | 提交前ms | worker排队ms | worker执行ms | 返回等待及IPC ms | 接收后验证ms | 总跨度ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method in sorted(gaps):
        values = {r['component']: r for r in summary if r['method'] == method}
        columns = [values[name]['mean_ms'] for name, _, _ in SPANS] + [values['total_ms']['mean_ms']]
        lines.append(f'| {method} | {values["total_ms"]["requests"]} | ' +
            ' | '.join(f'{v:.3f}' for v in columns) + ' |')
    lines += ['', '请求在下一控制周期或更晚消费；控制周期仍为100ms。返回等待段同时包括进程通信和事件调度，'
        '不能全称为模型计算或网络开销。该结构意味着只减少神经网络计算、增加GPU占用或减少某一段耗时，'
        '不保证观测至最终验证跨度同步减少。80/100ms目标仍按原完整跨度判定；本次没有扣除等待、'
        '修改采样周期或改变承诺队列。更短时延需要单独研究结果接收与最终重检查的调度结构，并重新检验队列一致性。', '',
        f'逐请求分段、消费周期及来源哈希：`{args.output.as_posix()}`。']
    args.report.write_text(old.rstrip()+'\n'+'\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(requests=len(per_request), gaps={m: dict(c) for m, c in gaps.items()}), flush=True)


if __name__ == '__main__':
    main()
