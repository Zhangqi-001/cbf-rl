"""Paired development analysis; keeps map clusters and collision semantics intact."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import ROOT, read, save, csv_write, sha


def summarize(rows):
    n = len(rows)
    steps = sum(r['steps'] for r in rows)
    return dict(episodes=n, map_groups=len({r['map_group'] for r in rows}),
        success=sum(r['success'] for r in rows),
        geometric_contact=sum(r['geometric_contact'] for r in rows),
        conservative_collision_flags=sum(r['collision'] for r in rows),
        collision_classes=dict(Counter(r['collision_class'] for r in rows)),
        timeout=sum(r['timeout'] for r in rows),
        no_valid_backup_steps=sum(r['no_valid_backup_steps'] for r in rows),
        no_backup_step_rate=sum(r['no_valid_backup_steps'] for r in rows)/steps,
        deadline_miss_rate=sum(r['executor_deadline_misses'] for r in rows)/steps,
        mean_episode_s=float(np.mean([r['sim_s'] for r in rows])),
        mean_success_time_s=(float(np.mean([r['sim_s'] for r in rows if r['success']]))
                             if any(r['success'] for r in rows) else None),
        mean_tv_per_m=float(np.mean([r['tv_per_m'] for r in rows])),
        accepted_reference_intervention_energy=float(np.mean([
            r['accepted_reference_intervention_energy'] for r in rows])),
        physical_steps=steps, success_rate=sum(r['success'] for r in rows)/n,
        contact_rate=sum(r['geometric_contact'] for r in rows)/n,
        timeout_rate=sum(r['timeout'] for r in rows)/n)


def compare(candidate, reference):
    c = {(r['profile'], r['case_id']): r for r in candidate}
    b = {(r['profile'], r['case_id']): r for r in reference}
    assert c.keys() == b.keys(), 'Only compare a fully paired grid.'
    for k in c:
        assert c[k]['latency_sha256'] == b[k]['latency_sha256']
        assert c[k]['map_group'] == b[k]['map_group']
    clusters = sorted({r['map_group'] for r in c.values()})
    values = np.array([[sum(int(c[k]['success'])-int(b[k]['success'])
                            for k in c if c[k]['map_group'] == g),
                        sum(c[k]['map_group'] == g for k in c)] for g in clusters], float)
    rng = np.random.default_rng(194531)
    sampled = values[rng.integers(len(values), size=(5000, len(values)))].sum(1)
    bounds = np.quantile(sampled[:, 0]/sampled[:, 1], [.025, .975]).tolist()
    common = [k for k in c if c[k]['success'] and b[k]['success']]
    def ratio(field):
        den = sum(b[k][field] for k in common)
        return sum(c[k][field] for k in common)/den-1 if den else None
    return dict(paired_episodes=len(c), map_groups=len(clusters),
        success_delta=float(values[:, 0].sum()/len(c)),
        success_delta_cluster_bootstrap_95=bounds,
        gained_success=[list(k) for k in c if c[k]['success'] and not b[k]['success']],
        lost_success=[list(k) for k in c if b[k]['success'] and not c[k]['success']],
        added_geometric_contacts=[list(k) for k in c if c[k]['geometric_contact'] and not b[k]['geometric_contact']],
        removed_geometric_contacts=[list(k) for k in c if b[k]['geometric_contact'] and not c[k]['geometric_contact']],
        no_valid_backup_steps_delta=sum(c[k]['no_valid_backup_steps']-b[k]['no_valid_backup_steps'] for k in c),
        common_success_episodes=len(common),
        common_success_travel_time_relative=ratio('sim_s'),
        common_success_tv_per_m_relative=ratio('tv_per_m'),
        common_success_intervention_energy_relative=ratio('accepted_reference_intervention_energy'),
        statistical_scope='historical development set; descriptive map-cluster bootstrap, not independent test')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', type=Path, default=[
        ROOT/'evaluation/development_layers_v3_cached', ROOT/'evaluation/plain500k_development'])
    parser.add_argument('--output', type=Path, default=ROOT/'analysis/development_plain500k')
    args = parser.parse_args()
    rows, sources = [], {}
    for run in args.runs:
        assert read(run/'completed.json')['complete_grid']
        for path in sorted(run.glob('*/rows/*.json')):
            rows.append(read(path))
            sources[path.as_posix()] = sha(path)
    methods = sorted({r['method'] for r in rows})
    assert len({(r['method'], r['profile'], r['case_id']) for r in rows}) == len(rows)
    result = []
    for method in methods:
        for profile in ['all', *sorted({r['profile'] for r in rows})]:
            group = [r for r in rows if r['method'] == method and (profile == 'all' or r['profile'] == profile)]
            result.append(dict(method=method, profile=profile, **summarize(group)))
    paired = {method: compare([r for r in rows if r['method'] == method],
                              [r for r in rows if r['method'] == 'frozen_sac'])
              for method in methods if method != 'frozen_sac'}
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/'summary.json', result)
    csv_write(args.output/'summary.csv', result)
    save(args.output/'paired_vs_frozen.json', paired)
    save(args.output/'sources.json', sources)
    lines = ['# 本地开发对照：完整执行层比较与普通500k适配', '',
        '113个历史/重复开发配置分别使用两组共同延迟。相同地图、动态实例和延迟保持配对；这些数据用于开发，不作为独立泛化结论。', '',
        '| 方法 | 回合 | 成功 | 实体接触 | 保守碰撞停止 | 超时 | 无有效备用步数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in result:
        if r['profile'] == 'all':
            lines.append(f"| {r['method']} | {r['episodes']} | {r['success']} | {r['geometric_contact']} | {r['conservative_collision_flags']} | {r['timeout']} | {r['no_valid_backup_steps']} |")
    p = paired['plain_residual_500k'] if 'plain_residual_500k' in paired else None
    if p:
        lo, hi = p['success_delta_cluster_bootstrap_95']
        lines += ['', f"普通500k残差SAC相对冻结SAC成功率变化为{100*p['success_delta']:.2f}个百分点，按地图聚类重采样的描述性95%区间为[{100*lo:.2f}, {100*hi:.2f}]个百分点。新增成功{len(p['gained_success'])}回合、失去成功{len(p['lost_success'])}回合。",
            '', f"共同成功的{p['common_success_episodes']}回合中，通行时间变化{100*p['common_success_travel_time_relative']:.2f}%，单位距离控制总变差变化{100*p['common_success_tv_per_m_relative']:.2f}%，全物理区间相对最近已接受请求的干预能量变化{100*p['common_success_intervention_energy_relative']:.2f}%。该干预参照可能陈旧，不能与只在带名义元数据区间计算的旧指标混用。"]
    lines += ['', '固定策略的无安全、可见CBF、朴素遮挡与Backup CBF属于执行层消融，均使用原冻结SAC；不能冒充在各自执行层下独立充分训练的SAC基线。', '',
        '实体接触由保存轨迹的稠密几何审计计算。保守碰撞停止、未解析标记、动力学异常和超时分别保留；类别不能合并为实体接触。无安全层没有备用，其备用指标不适用。', '',
        '这里的共同延迟回放用于公平行为归因。完整安全链耗时包含回放服务时间，不能用它证明本地优化后的实时p95/p99已经达标。持续认证步数为0，认证内零接触不能作为非空证书的性能证据。', '',
        f"原始逐回合记录、模型哈希和延迟脚本位于：{', '.join(p.as_posix() for p in args.runs)}。可复现分析入口：`python -m src.local_goal.development_analysis`。"]
    (Path('research')/'LOCAL_GOAL_DEVELOPMENT_COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(episodes=len(rows), methods=len(methods), output=args.output.as_posix()))


if __name__ == '__main__':
    main()
