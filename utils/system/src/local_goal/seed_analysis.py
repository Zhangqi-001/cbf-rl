"""Matched seed comparisons with map/seed resampling and nested test instances."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .development_analysis import summarize, compare


SEEDS = [194501, 194502, 194503]
CANDIDATES = ['masked_outcome_residual_500k', 'masked_outcome_seed194502', 'masked_outcome_seed194503']
BASELINES = ['plain_residual_500k', 'plain_residual_seed194502', 'plain_residual_seed194503']


def crossed_intervals(pairs, maps):
    # Training seeds and layouts are sampled independently. Every dynamic
    # instance and both delay profiles of a selected map remain together.
    names = ['success', 'geometric_contact', 'timeout', 'no_valid_backup_steps']
    delta = np.zeros((len(pairs), len(maps), len(names)), float)
    exposure = np.zeros((len(pairs), len(maps)), float)
    for s, (candidate, baseline) in enumerate(pairs):
        c = {(r['profile'], r['case_id']): r for r in candidate}
        b = {(r['profile'], r['case_id']): r for r in baseline}
        assert c.keys() == b.keys()
        for g, group in enumerate(maps):
            selected = [k for k in c if c[k]['map_group'] == group]
            exposure[s, g] = len(selected)
            for j, name in enumerate(names):
                delta[s, g, j] = sum(float(c[k][name])-float(b[k][name]) for k in selected)
    rng = np.random.default_rng(194561)
    bootstrap = []
    for _ in range(5000):
        si = rng.integers(len(pairs), size=len(pairs))
        gi = rng.integers(len(maps), size=len(maps))
        numerator = delta[si[:, None], gi[None, :]].sum((0, 1))
        denominator = exposure[si[:, None], gi[None, :]].sum()
        bootstrap.append(numerator/denominator)
    return {name: dict(estimate=float(delta[:, :, j].sum()/exposure.sum()),
        crossed_bootstrap_95=np.quantile(np.asarray(bootstrap)[:, j], [.025, .975]).tolist(),
        unit='steps per episode' if name == 'no_valid_backup_steps' else 'rate difference')
        for j, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    rows, sources = [], {}
    for run in args.runs:
        receipt = read(run/'completed.json')
        assert receipt['complete_grid'] and receipt['independent'], run
        definition = read(run/'definition.json')
        assert definition['split'] == 'independent'
        files = sorted(run.glob('*/rows/*.json'))
        assert len(files) == receipt['episodes']
        for path in files:
            row = read(path)
            assert row['policy_updates'] == 0
            rows.append(row)
            sources[path.as_posix()] = sha(path)
    assert len({(r['method'], r['profile'], r['case_id']) for r in rows}) == len(rows)
    maps = sorted({r['map_group'] for r in rows})
    assert len(maps) == 200
    groups = {method: [r for r in rows if r['method'] == method] for method in set(CANDIDATES+BASELINES)}
    for seed, candidate, baseline in zip(SEEDS, CANDIDATES, BASELINES):
        for method in [candidate, baseline]:
            assert len(groups[method]) == 1600
            assert {r['checkpoint_training_seed'] for r in groups[method]} == {seed}
            assert {r['checkpoint_physical_steps'] for r in groups[method]} == {500000}
    pairs = [(groups[c], groups[b]) for c, b in zip(CANDIDATES, BASELINES)]
    per_seed = []
    paired = []
    for seed, (c, b) in zip(SEEDS, pairs):
        for name, subset in [('candidate', c), ('plain', b)]:
            per_seed.append(dict(seed=seed, group=name, **summarize(subset)))
        result = compare(c, b)
        result['statistical_scope'] = 'independent fixed-policy maps; map-cluster bootstrap within one training seed'
        paired.append(dict(seed=seed, **result))
    aggregate = {}
    for name, methods in [('candidate', CANDIDATES), ('plain', BASELINES)]:
        subset = [r for r in rows if r['method'] in methods]
        result = summarize(subset)
        result['training_seeds'] = len(SEEDS)
        rates = [r['success_rate'] for r in per_seed if r['group'] == name]
        result['seed_success_rate_mean'] = float(np.mean(rates))
        result['seed_success_rate_sd'] = float(np.std(rates, ddof=1))
        result['unique_map_groups'] = len(maps)
        result['unique_configurations'] = len({r['case_id'] for r in subset})
        result['episodes_are_independent_units'] = False
        aggregate[name] = result
    intervals = crossed_intervals(pairs, maps)
    common_c, common_b = [], []
    for candidate, baseline in pairs:
        cc = {(r['profile'], r['case_id']): r for r in candidate}
        bb = {(r['profile'], r['case_id']): r for r in baseline}
        for key in cc:
            if cc[key]['success'] and bb[key]['success']:
                common_c.append(cc[key]); common_b.append(bb[key])
    common = dict(paired_success_episodes=len(common_c))
    for field in ['sim_s', 'tv_per_m', 'accepted_reference_intervention_energy']:
        denominator = sum(r[field] for r in common_b)
        common[field+'_relative_change'] = (sum(r[field] for r in common_c)/denominator-1
            if denominator else None)
    scope = ('All three predeclared final 500k seeds; 200 layout clusters. '
        'Map and training-seed crossed bootstrap; target instances and two delays nested in map. '
        'Only three seeds are available; uncertainty is descriptive and seed generalization remains imprecise.')
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output/'per_seed.csv', per_seed)
    save(args.output/'per_seed.json', per_seed)
    save(args.output/'paired_per_seed.json', paired)
    save(args.output/'aggregate.json', aggregate)
    save(args.output/'crossed_intervals.json', intervals)
    save(args.output/'common_success.json', common)
    save(args.output/'sources.json', sources)
    save(args.output/'receipt.json', dict(episodes=len(rows), seeds=SEEDS, maps=maps,
        source_runs=[p.as_posix() for p in args.runs], scope=scope, policy_updates=0,
        independent_test_model_selection=False))
    lines = ['# 独立测试：三种子匹配结果', '', scope, '',
        '| 种子 | 方法 | 回合 | 成功 | 实体接触 | 超时 | 无备用步/物理步 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in per_seed:
        lines.append(f'| {r["seed"]} | {r["group"]} | {r["episodes"]} | {r["success"]} | '
            f'{r["geometric_contact"]} | {r["timeout"]} | {r["no_valid_backup_steps"]}/{r["physical_steps"]} |')
    lines += ['', '不同种子复用相同800配置和两组延迟；每组4800回合不代表4800个独立布局。', '']
    for group, r in aggregate.items():
        lines.append(f'- {group}：成功率 {100*r["success_rate"]:.2f}%，种子间标准差 '
            f'{100*r["seed_success_rate_sd"]:.2f} 个百分点；接触率 {100*r["contact_rate"]:.2f}%，'
            f'超时率 {100*r["timeout_rate"]:.2f}%。')
    for name, r in intervals.items():
        scale = 1 if name == 'no_valid_backup_steps' else 100
        lower, upper = np.asarray(r['crossed_bootstrap_95'])*scale
        lines.append(f'- candidate − plain，{name}：{r["estimate"]*scale:.3f}，'
            f'地图/种子交叉重采样95%区间 [{lower:.3f}, {upper:.3f}]；'
            f'{"步/回合" if scale == 1 else "百分点"}。')
    lines += ['', f'可复现数据：{args.output.as_posix()}。全部权重、测试清单和分母沿用评价前冻结定义。']
    args.report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(episodes=len(rows), aggregate=aggregate, intervals=intervals), flush=True)


if __name__ == '__main__':
    main()
