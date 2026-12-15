"""Summarize a complete, paired development future-factor diagnostic."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from .common import csv_write, read, save, sha


def score_models(paths, snapshots, groups, candidates, sources):
    """Infer from lawful inputs once per snapshot, before looking up outcomes."""
    if not paths:
        return []
    from .common import setup
    setup(True)
    import torch
    from .branches import maneuver_library
    from .value import load_value
    assert torch.cuda.is_available(), 'Use the local CUDA device for this neural diagnostic'
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    actions = torch.as_tensor(np.asarray([maneuver_library()[c][:2] for c in candidates],
        dtype=np.float32)*2, device='cuda')
    scored = []
    for path in paths:
        sources[str(path)] = sha(path)
        identity_path = path.parent/'data_identity.json'
        sources[str(identity_path)] = sha(identity_path)
        identity = read(identity_path)
        model = load_value(path, 'cuda', require_gate=False)
        for snapshot in snapshots:
            x = torch.as_tensor(np.repeat(np.asarray(snapshot['features'], dtype=np.float32)[None],
                len(candidates), axis=0), device='cuda')
            with torch.inference_mode():
                scores = model.score(x, actions).cpu().numpy()
            chosen = candidates[int(scores.argmax())]
            group = groups[snapshot['id']]
            cells = [group[chosen, r, d] for r in [0,1] for d in [0,1]]
            map_group = snapshot['case']['seed']//2
            role = ('training_maps' if map_group in identity['training_maps'] else
                'validation_maps' if map_group in identity['validation_maps'] else 'later_development_maps')
            scored.append(dict(model=path.parent.name, snapshot_id=snapshot['id'], map_role=role,
                selected_candidate=chosen, scores=scores.tolist(),
                sampled_future_successes=sum(r['success'] for r in cells),
                sampled_future_geometric_contacts=sum(r['geometric_contact'] for r in cells),
                unresolved_contacts=sum(r['collision_class']=='unresolved_flag' for r in cells),
                reference_policy_continuation=True, online_input_only=True))
        del model
    return scored


def first_difference(left, right, field):
    paired = sorted(left.keys() & right.keys())
    for tick in paired:
        if left[tick][field] != right[tick][field]:
            return tick
    return None


def diagnose_contacts(run, output, report):
    """Check stationary contact from existing dense audits and saved trajectories."""
    from .common import CONFIG
    cfg = read(CONFIG)
    assert sha(CONFIG) == read(run/'definition.json')['base_config_sha256']
    rows = [read(p) for p in sorted((run/'rows').glob('*.json'))]
    contacts, groups, sources = [], defaultdict(list), {}
    for row in rows:
        groups[row['snapshot_id']].append(row)
        if not row['geometric_contact']:
            continue
        assert sha(row['trace']) == row['trace_sha256']
        sources[row['trace']] = row['trace_sha256']
        with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
            trace = [json.loads(line) for line in stream]
        trailing = 0
        for record in reversed(trace):
            before, after = np.asarray(record['state']), np.asarray(record['state_after'])
            if (abs(before[3]) <= 1e-9 and abs(after[3]) <= 1e-9 and
                    np.linalg.norm(after[:2]-before[:2]) <= 1e-9):
                trailing += 1
            else:
                break
        # Contact can occur anywhere in the final 100-ms interval. Only the
        # preceding complete stationary intervals provide a duration bound.
        lower = max(0, trailing-1)*cfg['dt']
        contacts.append(dict(snapshot_id=row['snapshot_id'], candidate=row['candidate'],
            target_future=row['target_future'], delay_future=row['delay_future'],
            terminal_tick=row['finish_tick'], terminal_speed=row['terminal_state'][3],
            dynamic_contact=row['minimum_terminal_dynamic_gap'] is not None and
                row['minimum_terminal_dynamic_gap'] <= 0,
            static_contact=row['minimum_terminal_static_gap'] is not None and
                row['minimum_terminal_static_gap'] <= 0,
            complete_trailing_stationary_intervals=trailing,
            stationary_before_contact_duration_lower_s=lower,
            minimum_terminal_dynamic_gap=row['minimum_terminal_dynamic_gap']))
    feasible = []
    for identifier, group in sorted(groups.items()):
        candidates = sorted({r['candidate'] for r in group})
        safe, task = [], []
        for candidate in candidates:
            cells = [r for r in group if r['candidate'] == candidate]
            assert len(cells) == 4
            known_safe = all(r['collision_class']!='unresolved_flag' and not
                r['geometric_contact'] for r in cells)
            if known_safe:
                safe.append(candidate)
                if all(r['success'] for r in cells):
                    task.append(candidate)
        feasible.append(dict(snapshot_id=identifier,
            common_sampled_contact_free_candidates=safe,
            common_sampled_contact_free_task_success_candidates=task))
    durations = [r['stationary_before_contact_duration_lower_s'] for r in contacts]
    summary = dict(branches=len(rows), successes=sum(r['success'] for r in rows),
        geometric_contacts=len(contacts), timeouts=sum(r['timeout'] for r in rows),
        dynamic_contacts=sum(r['dynamic_contact'] for r in contacts),
        static_contacts=sum(r['static_contact'] for r in contacts),
        contacts_with_zero_terminal_speed=sum(abs(r['terminal_speed'])<=1e-9 for r in contacts),
        contacts_with_strictly_positive_stationary_duration_lower=sum(d>0 for d in durations),
        minimum_stationary_before_contact_lower_s=min(durations),
        maximum_stationary_before_contact_lower_s=max(durations), feasible_candidates=feasible)
    output.mkdir(parents=True, exist_ok=False)
    csv_write(output/'contacts.csv', contacts)
    save(output/'summary.json', summary)
    shutil.copy2(__file__, output/'source.py')
    save(output/'receipt.json', dict(source_sha256=sha(__file__), sources=sources,
        run_receipt_sha256=sha(run/'receipt.json'), geometric_contact_definition_unchanged=True,
        stationary_speed_and_displacement_tolerance=1e-9, interval_s=cfg['dt'],
        duration_semantics='lower bound excludes the final contact interval',
        new_physical_steps=0, parameters_updated=0, independent_test_used=False))
    old = report.read_text(encoding='utf-8')
    marker = '## 停车接触与任务可完成性的区别'
    assert marker not in old
    shutil.copy2(report, output/'report_before.md')
    lines = ['', marker, '',
        f"本批96条开发分支包含{summary['successes']}次成功、{summary['geometric_contacts']}次几何接触及"
        f"{summary['timeouts']}次超时。{summary['dynamic_contacts']}次接触由动态目标造成，"
        f"静态接触{summary['static_contacts']}次；{summary['contacts_with_zero_terminal_speed']}次接触的终末车速为零。"
        f"其中{summary['contacts_with_strictly_positive_stationary_duration_lower']}次在最终碰撞区间前已有严格为正的"
        f"连续静止时间下界，范围{min(durations):.1f}–{max(durations):.1f}s。"
        '下界只累计碰撞区间之前的完整100ms静止区间，不把终末零速直接等同于提前停车。', '',
        '| 快照 | 四未来共同未接触候选 | 四未来共同未接触且完成任务候选 |',
        '|---|---|---|']
    for r in feasible:
        lines.append(f"| {r['snapshot_id']} | {r['common_sampled_contact_free_candidates']} | "
            f"{r['common_sampled_contact_free_task_success_candidates']} |")
    lines += ['', '未接触与完成通行是不同目标；共同未接触候选仍可能依赖停车并最终超时。'
        '以上仅覆盖已采样未来和原回合时限，不能称为永久安全。该证据支持在更早时刻研究可持续反馈机动与任务接续，'
        '不能靠零速判据、改变接触定义或只提高单个预测分数宣称失效已解决。', '',
        '首个预声明快照的完整零残差参考曲线见'
        '`results/local_goal_20261107/figures/factorial_futures_v2_20261108/`。'
        '图选择未使用分支结果；曲线只在100ms时刻采样，接触标记使用原稠密几何审计。']
    report.write_text(old.rstrip()+'\n'+'\n'.join(lines)+'\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--models', nargs='*', type=Path, default=[])
    args = parser.parse_args()
    receipt = read(args.run / 'receipt.json')
    assert receipt['complete'] and not receipt['independent_test_loaded']
    definition = read(args.run / 'definition.json')
    assert sha(args.run / 'definition.json') == receipt['definition_sha256']
    assert sha(args.run / 'source.py') == receipt['source_sha256']
    groups, sources = defaultdict(dict), {}
    for path in sorted((args.run / 'rows').glob('*.json')):
        row = read(path)
        assert sha(row['trace']) == row['trace_sha256']
        assert row['same_initial_legal_input'] and row['same_initial_commitments']
        key = row['candidate'], row['target_future'], row['delay_future']
        assert key not in groups[row['snapshot_id']]
        groups[row['snapshot_id']][key] = row
        sources[str(path)] = sha(path)
    assert sum(map(len, groups.values())) == definition['expected_branches']
    summaries, comparisons, action_rows = [], [], []
    reference_traces = defaultdict(list)
    reference_last_probe = {}
    snapshot_metadata = []
    for identifier, rows in groups.items():
        traces = {}
        for key, row in rows.items():
            with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
                records = [json.loads(line) for line in stream]
            traces[key] = {r['tick']: r for r in records}
            assert len(traces[key]) == row['physical_steps']
        snapshot = read(args.run / 'snapshots' / f'{identifier}.json')
        snapshot_metadata.append(snapshot)
        assert snapshot['tick'] > 0
        reference_last_probe[snapshot['case']['id']] = max(
            reference_last_probe.get(snapshot['case']['id'], -1), snapshot['tick'])
        reference_traces[snapshot['case']['id']].append((identifier, traces[0, 0, 0]))
        assert len(rows) == len(definition['candidates']) * 4
        common, each_future = set(definition['candidates']), []
        all_known = all(r['collision_class'] != 'unresolved_flag' for r in rows.values())
        for target in [0, 1]:
            for delay in [0, 1]:
                success = {c for c in definition['candidates'] if rows[c, target, delay]['success']
                    and rows[c, target, delay]['collision_class'] != 'unresolved_flag'
                    and not rows[c, target, delay]['geometric_contact']}
                common &= success
                each_future.append(bool(success))
        for candidate in definition['candidates']:
            cells = [rows[candidate, target, delay] for target in [0, 1] for delay in [0, 1]]
            action_rows.append(dict(snapshot_id=identifier, candidate=candidate,
                descriptor=cells[0]['descriptor'], success_cells=sum(r['success'] for r in cells),
                known_geometric_contact_cells=sum(r['geometric_contact'] for r in cells),
                unresolved_cells=sum(r['collision_class']=='unresolved_flag' for r in cells),
                timeout_cells=sum(r['timeout'] for r in cells),
                cells_with_macro_application=sum(r['actual_applications'] > 0 for r in cells),
                macro_request_application_intervals=sum(r['actual_applications'] for r in cells),
                common_contact_free_success=candidate in common))
            for factor in ['target_future', 'delay_future']:
                for fixed in [0, 1]:
                    left_key = (candidate, 0, fixed) if factor == 'target_future' else (candidate, fixed, 0)
                    right_key = (candidate, 1, fixed) if factor == 'target_future' else (candidate, fixed, 1)
                    left, right = rows[left_key], rows[right_key]
                    tl, tr = traces[left_key], traces[right_key]
                    target_difference = first_difference(tl, tr, 'target_after_evaluator')
                    if factor == 'delay_future':
                        assert target_difference is None, 'Target changed under delay-only intervention'
                    comparisons.append(dict(snapshot_id=identifier, candidate=candidate, factor=factor,
                        fixed_other_factor=fixed,
                        success_changed=left['success'] != right['success'],
                        geometric_contact_changed=(left['geometric_contact'] != right['geometric_contact'])
                            if left['collision_class']!='unresolved_flag' and
                            right['collision_class']!='unresolved_flag' else None,
                        conservative_stop_changed=left['collision_flag'] != right['collision_flag'],
                        timeout_changed=left['timeout'] != right['timeout'],
                        physical_steps_delta=right['physical_steps'] - left['physical_steps'],
                        first_target_divergence_tick=target_difference,
                        first_control_divergence_tick=first_difference(tl, tr, 'control'),
                        common_observed_ticks=len(tl.keys() & tr.keys())))
        summaries.append(dict(snapshot_id=identifier, tick=snapshot['tick'],
            detected_at_snapshot=snapshot['detected_ever'], pending_at_snapshot=snapshot['pending_present'],
            cells=len(rows), contact_labels_complete=all_known,
            common_contact_free_success_candidates=sorted(common) if all_known else None,
            each_future_has_contact_free_success=all(each_future) if all_known else None,
            zero_residual_common_success=(0 in common) if all_known else None,
            training_selected_constant_common_success=(6 in common) if all_known else None,
            scope='sampled futures and one macro followed by the frozen reference policy only'))
    suffix_parity = []
    for case, entries in reference_traces.items():
        for i, (left_id, left) in enumerate(entries):
            for right_id, right in entries[i+1:]:
                shared = sorted(left.keys() & right.keys())
                assert shared
                maximum_state_error = max(float(np.max(np.abs(np.asarray(left[t]['state_after']) -
                    np.asarray(right[t]['state_after'])))) for t in shared)
                maximum_control_error = max(float(np.max(np.abs(np.asarray(left[t]['control']) -
                    np.asarray(right[t]['control'])))) for t in shared)
                assert maximum_state_error < 1e-10 and maximum_control_error < 1e-10
                assert first_difference(left, right, 'target_after_evaluator') is None
                assert max(left) == max(right)
                suffix_parity.append(dict(case_id=case, left=left_id, right=right_id,
                    common_ticks=len(shared), maximum_state_error=maximum_state_error,
                    maximum_control_error=maximum_control_error, terminal_ticks_equal=True,
                    target_trajectory_equal=True))
    factors = []
    for name in ['target_future', 'delay_future']:
        selected = [r for r in comparisons if r['factor'] == name]
        factors.append(dict(factor=name, pairs=len(selected),
            pairs_with_target_path_divergence=sum(r['first_target_divergence_tick'] is not None for r in selected),
            pairs_with_control_divergence=sum(r['first_control_divergence_tick'] is not None for r in selected),
            pairs_with_success_change=sum(r['success_changed'] for r in selected),
            pairs_with_known_contact_change=sum(r['geometric_contact_changed'] is True for r in selected),
            pairs_with_unknown_contact_comparison=sum(r['geometric_contact_changed'] is None for r in selected),
            pairs_with_stop_change=sum(r['conservative_stop_changed'] for r in selected),
            pairs_with_timeout_change=sum(r['timeout_changed'] for r in selected)))
    model_scores = score_models(args.models, snapshot_metadata, groups,
        definition['candidates'], sources)
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output / 'action_cells.csv', action_rows)
    csv_write(args.output / 'paired_effects.csv', comparisons)
    csv_write(args.output / 'factor_summary.csv', factors)
    save(args.output / 'snapshots.json', summaries)
    save(args.output / 'factor_summary.json', factors)
    save(args.output / 'reference_suffix_parity.json', suffix_parity)
    save(args.output / 'model_scores.json', model_scores)
    csv_write(args.output / 'model_scores.csv', model_scores)
    shutil.copy2(__file__, args.output / 'source.py')
    save(args.output / 'receipt.json', dict(complete=True, input_receipt_sha256=sha(args.run/'receipt.json'),
        source_sha256=sha(__file__), sources=sources, snapshots=len(summaries),
        branches=definition['expected_branches'], independent_test_used=False,
        model_weights_loaded=bool(args.models), neural_inference_device='local_cuda' if args.models else None,
        parameters_updated=0, physical_steps=0,
        input_branch_physical_steps=receipt['physical_steps'],
        input_snapshot_collection_steps=sum(t+1 for t in reference_last_probe.values()),
        input_total_physical_steps=receipt['physical_steps']+sum(t+1 for t in reference_last_probe.values()),
        preserved_commitments_and_initial_features=True, delay_only_target_paths_equal=True,
        unmodified_future_reference_suffixes_verified=len(suffix_parity),
        scope='paired causal intervention within four fixed development snapshots; not population performance'))
    lines = ['# 中途快照的未来目标与新请求延迟因子诊断', '',
        f"在511、620两个既有开发案例各取两个预声明中途派发快照，共{len(summaries)}状态、"
        f"{definition['expected_branches']}条完整后续分支，分支累计{receipt['physical_steps']}物理步，"
        f"原始快照采集另有{sum(t+1 for t in reference_last_probe.values())}步。"
        '原Actor、车辆动力学、安全边界、碰撞口径及参考后续策略保持不变，没有训练更新或独立测试读取。', '',
        '同一快照固定完整历史、当前目标边/位置、合法观测和已承诺的ready/apply时间。'
        '离线评估器保留原目标随机数状态或换用预声明未来随机数流；另一因素只替换快照之后新发起请求的'
        'planner计算/IPC时间，当前请求和未来观测、反馈执行、重检查时钟保持原值。'
        '六个候选为0、6、7、8、9、10，各交叉2×2未来。所有分支首个96维在线输入精确一致。', '',
        '| 快照 | 已显露 | 接触标签完整 | 对四个未来共同无接触成功的候选 |',
        '|---|---|---|---|']
    for r in summaries:
        lines.append(f"| {r['snapshot_id']} | {r['detected_at_snapshot']} | "
            f"{r['contact_labels_complete']} | {r['common_contact_free_success_candidates']} |")
    lines += ['', '| 变化因素 | 配对数 | 目标轨迹不同 | 控制不同 | 成功不同 | 已知实体接触不同 | 超时不同 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in factors:
        lines.append(f"| {r['factor']} | {r['pairs']} | {r['pairs_with_target_path_divergence']} | "
            f"{r['pairs_with_control_divergence']} | {r['pairs_with_success_change']} | "
            f"{r['pairs_with_known_contact_change']} | {r['pairs_with_timeout_change']} |")
    if model_scores:
        lines += ['', '## 冻结价值模型的合法输入选择', '',
            '每个模型仅接收相同快照的96维合法特征与六个动作，先评分选动作，再查询已完成分支。'
            '表中为该一次机动后继续冻结参考策略的四个采样未来，未部署反复重选策略，也未改选权重或阈值。', '',
            '| 模型 | 快照 | 地图角色 | 候选 | 成功未来数/4 | 实体接触未来数/4 | 未解析 |',
            '|---|---|---|---:|---:|---:|---:|']
        for r in model_scores:
            lines.append(f"| {r['model']} | {r['snapshot_id']} | {r['map_role']} | "
                f"{r['selected_candidate']} | {r['sampled_future_successes']} | "
                f"{r['sampled_future_geometric_contacts']} | {r['unresolved_contacts']} |")
    lines += ['', '目标路径比较只覆盖两条分支共同存活的时间，不把提前结束后的未知路径补齐。'
        '不同动作共享同一快照，配对行也不是独立地图样本；本表只解释这些开发状态及已采样未来的因果敏感性。'
        '若未来随机数不同但目标实际路径未分叉，就不能据此认定目标变化不影响控制。'
        '共同候选为空仅限六机动和固定后续，不能证明物理不可避免，也不构成持续安全集。', '',
        f'原始分支、轨迹和同输入/承诺检查：`{args.run.as_posix()}`。'
        f'逐动作配对与来源哈希：`{args.output.as_posix()}`。']
    assert not args.report.exists()
    args.report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    diagnose_contacts(args.run, args.output/'contacts', args.report)
    print(dict(snapshots=summaries, factors=factors), flush=True)


if __name__ == '__main__':
    main()
