"""Paired development diagnostic: one scored macro versus repeated selection.

The first candidate decision is identical to the saved repeated-selector run.
After its 12-tick request window the single-macro arm returns to frozen SAC.
This tests deployment frequency; it is not an independent method comparison.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .common import CONFIG, ROOT, csv_write, read, save, setup, sha


def episode(case, method, original_method, spec, profile, folder, cfg):
    from . import value
    from .benchmark import episode as benchmark_episode
    load = value.load_value
    calls = []

    def load_single_macro(*args, **kwargs):
        model = load(*args, **kwargs)
        original_score = model.score

        def score(x, action):
            if not calls:
                result = original_score(x, action)
            else:
                # The zero residual is the unmodified frozen policy. No new
                # safety rule, threshold or future observation is introduced.
                result = -action.square().sum(-1)
                assert bool((action.abs().sum(-1) == 0).any())
            selected = int(result.argmax().item())
            calls.append(dict(call=len(calls), learned_score_used=not calls,
                selected_residual=action[selected].detach().cpu().tolist()))
            return result

        model.score = score
        return model

    value.load_value = load_single_macro
    try:
        row = benchmark_episode(case, method, spec['checkpoint'], profile, folder, cfg,
                                spec, exact_cache=True, record_features=True)
        assert calls and sum(c['learned_score_used'] for c in calls) == 1
        assert all(np.array_equal(c['selected_residual'], [0., 0.]) for c in calls[1:])
        save(Path(folder)/'selection_calls'/f'{case["id"]}_{method}.json', calls)
        return row
    finally:
        value.load_value = load


def trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def analyze(folder, original):
    original_rows = {(r['case_id'],r['method'],r['profile']):r
        for p in original.glob('*/rows/*.json') for r in [read(p)]}
    definition = read(folder/'definition.json')
    pairs = []
    all_rows = []
    for p in sorted(folder.glob('*/rows/*.json')):
        row = read(p)
        original_method = definition['original_methods'][row['method']]
        before = original_rows[(row['case_id'], original_method, row['profile'])]
        a, b = trace(before['trace']), trace(row['trace'])
        n = min(len(a),len(b))
        differences = [i for i in range(n) if not np.allclose(a[i]['physical_input'],
            b[i]['physical_input'], rtol=0., atol=1e-10)]
        first = differences[0] if differences else None
        # Both arms issue precisely the same requests during the first macro.
        assert first is None or first >= 12, (row['case_id'],row['method'],first)
        pair = dict(case_id=row['case_id'],profile=row['profile'],original_method=original_method,
            single_method=row['method'],first_physical_difference_s=None if first is None else first*.1,
            identical_first_12_physical_inputs=True)
        for name in ['success','geometric_contact','timeout','steps','sim_s','waiting_s',
                     'no_valid_backup_steps','accepted_reference_intervention_energy']:
            pair['repeated_'+name]=before.get(name)
            pair['single_'+name]=row.get(name)
        pairs.append(pair)
        all_rows.append(row)
    assert len(pairs) == 16
    csv_write(folder/'summary.csv', all_rows)
    csv_write(folder/'paired_deployment.csv', pairs)
    groups=[]
    for method in sorted(definition['original_methods']):
        group=[p for p in pairs if p['single_method']==method]
        groups.append(dict(method=method,episodes=len(group),**{
            mode+'_'+metric:sum(int(p[mode+'_'+metric]) for p in group)
            for mode in ['repeated','single'] for metric in ['success','geometric_contact','timeout']}))
    save(folder/'paired_deployment.json', dict(groups=groups,pairs=pairs,
        development_only=True,independent_test_used=False,actor_training_steps=0,
        interpretation='effect of switching from repeated learned residual selection to a single initial macro '
                       'followed by frozen SAC; no claim that repeated policy improvement is inherently invalid'))
    report=['# 单次机动与反复排序的配对开发诊断','',
        '在相同四个历史开发配置、两组共同延迟下，使用相同两种已修订价值模型和原Stage3E执行器。'
        '重复组复用已完成原始轨迹；新增组只在第一机动窗口使用相同价值排序，12tick后所有请求残差为零，'
        '回到原冻结SAC。真实执行仍由相同安全层决定。没有修改模型、标签、碰撞判定或目标运动。', '',
        '16组配对均检查前12个物理输入一致，之后差异才来自是否继续施加学习残差。'
        '这是在线调用方式的局部因果比较，不是对任意准确参考策略Q的否定，也不是独立泛化验证。'
        '一次初始机动后恢复基础策略没有充分利用学习模型；它主要辨识额外重复决策是否造成可观测退化。','',
        '| 价值模型 | 配对回合 | 重复成功 | 单次成功 | 重复接触 | 单次接触 | 重复超时 | 单次超时 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        report.append(f"| {g['method']} | {g['episodes']} | {g['repeated_success']} | {g['single_success']} | "
            f"{g['repeated_geometric_contact']} | {g['single_geometric_contact']} | {g['repeated_timeout']} | {g['single_timeout']} |")
    report+=['','| 配置 | 模型 | 延迟 | 首次物理分歧s | 重复成功/接触 | 单次成功/接触 |',
        '|---|---|---|---:|---|---|']
    for p in pairs:
        report.append(f"| {p['case_id']} | {p['single_method']} | {p['profile']} | {p['first_physical_difference_s']} | "
            f"{int(p['repeated_success'])}/{int(p['repeated_geometric_contact'])} | "
            f"{int(p['single_success'])}/{int(p['single_geometric_contact'])} |")
    report+=['', '若单次组改善，只能归因本次干预中停止后续学习残差的总效应；'
        '价值近似误差、状态分布变化、观测不充分与后续策略差异仍须进一步区分。'
        '若两组同样失败，不能据此排除其他时刻或机动的作用。'
        '本诊断不替换旧独立测试、不选择新Actor检查点、不启动强化学习训练。','',
        f'逐回合记录与合法策略输入：`{folder.as_posix()}`；原重复组：`{original.as_posix()}`。']
    text='\n'.join(report)+'\n'
    (folder/'REPORT.md').write_text(text,encoding='utf-8')
    Path('research/LOCAL_GOAL_POLICY_CONTINUATION_DIAGNOSIS.md').write_text(text,encoding='utf-8')
    save(folder/'receipt.json',dict(episodes=16,development_only=True,independent_test_used=False,
        first_macro_physical_parity_verified=True,source_sha256=sha(__file__),
        original_definition_sha256=sha(original/'definition.json'),definition_sha256=sha(folder/'definition.json'),
        row_hashes={p.as_posix():sha(p) for p in sorted(folder.glob('*/rows/*.json'))},
        actor_training_steps=0,weights_or_threshold_updated=False,
        online_selection_schedule_changed=True,
        source_hashes={p.as_posix():sha(p) for p in [Path(__file__),
            Path('src/local_goal/benchmark.py'),Path('src/local_goal/env.py'),Path('src/local_goal/value.py')]}))
    save(folder/'completed.json',dict(episodes=16,complete_grid=True,independent=False,policy_updates=0))
    print(dict(groups=groups,paired_prefix_parity=True),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--original',type=Path,default=ROOT/'evaluation/v4_supported_key')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--wait-for',type=Path)
    args=p.parse_args()
    if args.wait_for:
        while not args.wait_for.exists():time.sleep(15)
        assert read(args.wait_for)['all_surviving_affinities_restored']
    setup(True)
    import psutil
    psutil.Process().cpu_affinity([4,5,6,7])
    cfg=read(CONFIG)
    base=read(args.original/'definition.json')
    assert base['split']=='key' and read(args.original/'completed.json')['complete_grid']
    assert base['config_sha256']==sha(CONFIG)
    specs=base['learned_policies']
    mapping={m+'_single_macro':m for m in specs}
    definition=dict(split='key_development_diagnostic',cases=base['cases'],profiles=base['profiles'],
        original_methods=mapping,policies=specs,config_sha256=sha(CONFIG),policy_updates=0,
        first_macro_ticks=12,no_independent_test=True,same_safety_executor=True)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'definition.json',definition)
    shutil.copy2(CONFIG,args.output/'config.json')
    shutil.copy2(__file__,args.output/'source.py')
    tasks=[]
    for profile in base['profiles']:
        folder=args.output/profile
        for name in ['rows','events','traces','selection_calls']:(folder/name).mkdir(parents=True)
        for case in base['cases']:
            for method,original in mapping.items():
                tasks.append((case,method,original,specs[original],profile,str(folder),cfg))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        completed=0
        for future in as_completed([pool.submit(episode,*task) for task in tasks]):
            r=future.result();completed+=1
            save(args.output/'status.json',dict(completed=completed,expected=len(tasks)))
            print({k:r[k] for k in ['case_id','method','profile','success','geometric_contact']},flush=True)
    analyze(args.output,args.original)


if __name__=='__main__':
    main()
