"""Paired frozen-policy comparisons with nested map-level uncertainty."""
import argparse
from collections import Counter
from pathlib import Path

from .common import ROOT, csv_write, read, save, sha
from .development_analysis import compare, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--references', nargs='+', default=['frozen_sac', 'plain_residual_500k'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    rows, sources, definitions = [], {}, []
    for run in args.runs:
        receipt = read(run / 'completed.json')
        assert receipt['complete_grid'], f'Incomplete run: {run}'
        definition = read(run / 'definition.json')
        definitions.append(definition)
        files = sorted(run.glob('*/rows/*.json'))
        assert len(files) == receipt['episodes']
        for path in files:
            row = read(path)
            assert row['policy_updates'] == 0
            rows.append(row)
            sources[path.as_posix()] = sha(path)
    splits = {d['split'] for d in definitions}
    assert len(splits) == 1, 'Development and independent evaluations must remain separate.'
    split = next(iter(splits))
    methods = sorted({r['method'] for r in rows})
    assert len({(r['method'], r['profile'], r['case_id']) for r in rows}) == len(rows)
    profiles = sorted({r['profile'] for r in rows})
    summaries = []
    for method in methods:
        for profile in ['all', *profiles]:
            group = [r for r in rows if r['method'] == method and
                     (profile == 'all' or r['profile'] == profile)]
            for target in ['all', 'present', 'absent']:
                subset = [r for r in group if target == 'all' or
                          bool(r['target_present']) == (target == 'present')]
                if not subset:
                    continue
                result = summarize(subset)
                result.update(method=method, profile=profile, target=target,
                    unique_configurations=len({r['case_id'] for r in subset}))
                if method == 'sac_no_safety':
                    result['no_valid_backup_steps'] = None
                    result['no_backup_step_rate'] = None
                summaries.append(result)
    pairs = {}
    scope = ('Independent frozen maps; map-cluster bootstrap with target instances and '
             'delay profiles nested within map.' if split == 'independent' else
             'Historical development maps; descriptive map-cluster bootstrap, not independent evidence.')
    for reference in args.references:
        assert reference in methods, reference
        reference_rows = [r for r in rows if r['method'] == reference]
        for method in methods:
            if method == reference:
                continue
            paired = compare([r for r in rows if r['method'] == method], reference_rows)
            paired['statistical_scope'] = scope
            pairs[f'{method}__vs__{reference}'] = paired
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / 'summary.json', summaries)
    csv_write(args.output / 'summary.csv', summaries)
    save(args.output / 'paired.json', pairs)
    save(args.output / 'sources.json', sources)
    save(args.output / 'receipt.json', dict(split=split, episodes=len(rows),
        methods=methods, references=args.references, map_groups=len({r['map_group'] for r in rows}),
        unique_configurations=len({r['case_id'] for r in rows}),
        source_runs=[p.as_posix() for p in args.runs], policy_updates=0,
        statistical_scope=scope, collision_classes=dict(Counter(r['collision_class'] for r in rows))))
    if args.report:
        title = '独立冻结测试' if split == 'independent' else '开发集固定策略比较'
        lines = [f'# {title}', '', scope, '',
            '| 方法 | 回合 | 成功 | 实体接触 | 超时 | 无备用步/物理步 |',
            '|---|---:|---:|---:|---:|---:|']
        for r in summaries:
            if r['profile'] == r['target'] == 'all':
                nb = 'NA' if r['no_valid_backup_steps'] is None else str(r['no_valid_backup_steps'])
                lines.append(f"| {r['method']} | {r['episodes']} | {r['success']} | "
                    f"{r['geometric_contact']} | {r['timeout']} | {nb}/{r['physical_steps']} |")
        lines += ['', '实体接触使用稠密几何审计；保守停止、超时及无备用不合并为碰撞。'
            '目标有/无、两组延迟和逐配置结果单列保存在分析目录。', '']
        for name, p in pairs.items():
            lo, hi = p['success_delta_cluster_bootstrap_95']
            lines.append(f"- {name}：成功率差 {100*p['success_delta']:.2f} 个百分点，"
                f"地图聚类95%区间 [{100*lo:.2f}, {100*hi:.2f}]；"
                f"新增/失去成功 {len(p['gained_success'])}/{len(p['lost_success'])}。")
        lines += ['', f"原始结果：{', '.join(p.as_posix() for p in args.runs)}。",
                  f'可复现配对指标：{args.output.as_posix()}/paired.json。']
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(dict(split=split, episodes=len(rows), methods=methods, output=args.output.as_posix()))


if __name__ == '__main__':
    main()
