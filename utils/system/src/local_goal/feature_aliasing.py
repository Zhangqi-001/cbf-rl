"""Exact input-equivalence conflicts in the saved development branch table.

Empirical label frequencies provide a finite-table oracle, not an estimate of
unseen Bayes risk. No predictor is fitted or changed by this diagnosis.
"""
import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

from .common import csv_write, read, save, setup, sha
from src.stage4b.metrics import average_precision_score, roc_auc_score


def shared_actions(x, actions, labels, masks, maps, paths):
    """Intersect measured outcomes of the same 12-tick candidate library."""
    assert np.array_equal(x, np.repeat(x[:, :1], x.shape[1], axis=1))
    state_groups = {}
    for i in range(len(x)):
        values = np.r_[x[i, 0], actions[i].ravel()]
        key = np.where(values == 0, 0, values).astype('<f4').tobytes()
        state_groups.setdefault(key, []).append(i)
    rows = []
    for key, members in state_groups.items():
        if len(members) < 2:
            continue
        descriptors = actions[members[0]]
        online = np.flatnonzero(np.abs(descriptors[:, 2] - 1) < 1e-7)
        assert 0 in online and len(online) == 6
        y = labels[members][:, online]
        known = masks[members][:, online, 4].astype(bool)
        productive = y[:, :, 3].astype(bool)
        known_contact_free_success = known & ~y[:, :, 4].astype(bool) & productive
        common = online[known_contact_free_success.all(axis=0)]
        all_known = bool(known.all())
        zero = int(np.flatnonzero(online == 0)[0])
        rows.append(dict(input_library_sha256=hashlib.sha256(key).hexdigest(),
            states=len(members), map_groups=len(set(maps[members].tolist())),
            sources=[paths[i] for i in members], online_candidates=online.tolist(),
            contact_labels_complete=all_known,
            common_task_success_candidates=online[productive.all(axis=0)].tolist(),
            common_known_contact_free_success_candidates=common.tolist(),
            zero_residual_common_success=bool(known_contact_free_success[:, zero].all()),
            each_future_has_known_contact_free_success=bool(known_contact_free_success.any(axis=1).all()),
            incompatible_sampled_futures=bool(all_known and not len(common) and
                known_contact_free_success.any(axis=1).all())))
    complete = [r for r in rows if r['contact_labels_complete']]
    summary = dict(aliased_state_library_groups=len(rows), states=sum(r['states'] for r in rows),
        groups_with_complete_contact_labels=len(complete),
        complete_groups_with_common_contact_free_success=sum(bool(r['common_known_contact_free_success_candidates']) for r in complete),
        complete_groups_with_zero_residual_common_success=sum(r['zero_residual_common_success'] for r in complete),
        complete_groups_with_common_success_beyond_zero=sum(bool(r['common_known_contact_free_success_candidates']) and
            not r['zero_residual_common_success'] for r in complete),
        complete_groups_with_each_future_success_but_no_common_action=sum(r['incompatible_sampled_futures'] for r in complete),
        complete_groups_without_success_in_at_least_one_future=sum(not r['each_future_has_known_contact_free_success'] for r in complete),
        scope='six fixed 12-tick macros followed by the frozen reference policy, on sampled futures only')
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    setup(False)
    from .outcome_v3 import dataset, HEADS

    definition = read(args.manifest)
    assert not definition.get('independent_outcomes_loaded', False)
    for path in definition['files']:
        assert all(r['case_id'].startswith('train_') and r['offline_truth_labels_only']
                   for r in read(path))
    x, actions, labels, masks, maps = dataset(args.manifest)
    flat = np.concatenate([x, actions], axis=2).reshape(-1, 99)
    # Float32 is the actual model input. Canonicalize signed zeros without
    # rounding, tolerance-based merging, or changing any finite nonzero value.
    flat = np.where(flat == 0, 0, flat).astype('<f4')
    keys = [row.tobytes() for row in flat]
    identities, indices = {}, []
    for key in keys:
        if key not in identities:
            identities[key] = len(identities)
        indices.append(identities[key])
    indices = np.asarray(indices)
    size = len(identities)
    counts = np.bincount(indices, minlength=size)
    paths = list(definition['files'])
    summaries, groups, examples = [], [], []
    yy, mm = labels.reshape(-1, 8), masks.reshape(-1, 8).astype(bool)
    for column, head in enumerate(HEADS[:7]):
        known = mm[:, column]
        target = yy[known, column]
        assert np.isin(target, [0, 1]).all()
        ids = indices[known]
        total = np.bincount(ids, minlength=size)
        positives = np.bincount(ids, weights=target, minlength=size)
        negatives = total - positives
        probability = positives / np.maximum(1, total)
        conflict = (positives > 0) & (negatives > 0)
        minority = np.minimum(positives, negatives)
        empirical_oracle = probability[ids]
        scores = dict(auc=None, auprc=None)
        if len(np.unique(target)) == 2:
            scores = dict(auc=roc_auc_score(target, empirical_oracle),
                          auprc=average_precision_score(target, empirical_oracle))
        row = dict(head=head, known=int(known.sum()), positives=int(target.sum()),
            unique_input_action_groups=int((total > 0).sum()),
            repeated_groups=int((total > 1).sum()),
            contradictory_groups=int(conflict.sum()),
            records_in_contradictory_groups=int(total[conflict].sum()),
            empirical_minimum_errors=int(minority.sum()),
            empirical_minimum_error_rate=float(minority.sum()/len(target)),
            empirical_minimum_brier=float((total*probability*(1-probability)).sum()/len(target)),
            finite_table_oracle_auc=scores['auc'], finite_table_oracle_auprc=scores['auprc'])
        summaries.append(row)
        for group in np.flatnonzero(total > 1):
            members = np.flatnonzero((indices == group) & known)
            state_ids = members // x.shape[1]
            digest = hashlib.sha256(keys[int(members[0])]).hexdigest()
            groups.append(dict(head=head, input_action_sha256=digest, records=int(total[group]),
                positives=int(positives[group]), negatives=int(negatives[group]),
                map_groups=len(set(maps[state_ids].tolist())), contradictory=bool(conflict[group])))
            if conflict[group] and len([r for r in examples if r['head'] == head]) < 10:
                examples.append(dict(head=head, input_action_sha256=digest,
                    records=[dict(source=paths[int(i//x.shape[1])],
                        branch_index=int(i%x.shape[1]), map_group=int(maps[i//x.shape[1]]),
                        label=int(yy[i,column])) for i in members]))
    sums = np.bincount(indices, weights=yy[:, 7], minlength=size)
    oracle_task = sums[indices]/counts[indices]
    task_floor = float(np.mean((yy[:, 7]-oracle_task)**2))
    action_summary, action_groups = shared_actions(x, actions, labels, masks, maps, paths)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/'summary.json', summaries)
    csv_write(args.output/'summary.csv', summaries)
    csv_write(args.output/'repeated_groups.csv', groups)
    save(args.output/'conflict_examples.json', examples)
    save(args.output/'shared_actions.json', action_groups)
    save(args.output/'shared_action_summary.json', action_summary)
    shutil.copy2(__file__, args.output/'source.py')
    receipt = dict(states=len(x), branches=len(flat), map_groups=len(set(maps.tolist())),
        feature_dimension=96, action_descriptor_dimension=3, exact_float32_equivalence=True,
        unique_input_action_groups=size, repeated_input_action_groups=int((counts>1).sum()),
        task_value_empirical_minimum_mse=task_floor,
        shared_action_summary=action_summary,
        data_manifest=args.manifest.as_posix(), data_manifest_sha256=sha(args.manifest),
        sources_sha256=sha(__file__), independent_test_loaded=False,
        parameters_updated=0, physical_plant_steps=0,
        oracle_scope='best group-constant scores on this labeled finite development table; not an unseen Bayes bound')
    save(args.output/'receipt.json', receipt)
    lines = ['# 合法特征等价与后果冲突诊断', '',
        f'读取冻结开发分支清单，共{len(x)}状态、{len(flat)}分支、{len(set(maps.tolist()))}地图。'
        '只对模型实际接收的96维float32特征与3维动作描述符逐字节判等；正负零统一，'
        '其他数值不取整、不按容差合并。实体接触只使用已知稠密几何标签，未知仍mask。', '',
        '| 预测头 | 已知标签 | 正例 | 重复输入组 | 冲突组 | 冲突组记录 | 最少分类错误 | 表内分组oracle AUC |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        auc = 'NA' if r['finite_table_oracle_auc'] is None else f"{r['finite_table_oracle_auc']:.6f}"
        lines.append(f"| {r['head']} | {r['known']} | {r['positives']} | {r['repeated_groups']} | "
            f"{r['contradictory_groups']} | {r['records_in_contradictory_groups']} | "
            f"{r['empirical_minimum_errors']} ({100*r['empirical_minimum_error_rate']:.3f}%) | {auc} |")
    lines += ['', '每个等价组按已知正例频率赋分，计算该有限表上受组内同分限制的最优排序；'
        '最少分类错误为各组正负例较小计数之和。该oracle直接读取全部开发标签，'
        '只能诊断表内一致性，不是可部署预测器，也不是未见数据的Bayes上限。'
        '大量单例可以使表内oracle接近完美，不能由此认定输入已包含足够的可泛化信息。', '',
        f'任务价值在相同输入组内采用均值时，表内最低MSE为{task_floor:.8f}。'
        '冲突说明当前表示不能确定区分这些已观测后果，但不能单独归因为隐藏未来：'
        '未编码的合法信念状态、观测截断和不同地图也可能造成表示等价。'
        '本次没有更换特征、训练模型、修改阈值或使用独立测试。', '',
        '应将冲突规模与实际模型误差同时解释；存在少量冲突并不证明0.90 AUC目标不可达到，'
        '弱预测也不能全部归因于不可观测性。上述分类错误率不等于闭环实体接触率。'
        '后续方法研究需分别检查合法风险状态压缩、'
        '同观测多未来采样及预测与实际执行的分布差异。', '',
        '## 相同观测下的共同候选动作', '',
        f"精确相同状态特征和完整候选库共有{action_summary['aliased_state_library_groups']}组、"
        f"{action_summary['states']}个状态，均来自各自相同地图。仅比较在线实际使用的六个12tick机动。"
        f"其中{action_summary['groups_with_complete_contact_labels']}组的所有候选接触标签完整；"
        '其他组不用于判定共同动作不存在。', '',
        f"完整标签组中，{action_summary['complete_groups_with_common_contact_free_success']}组存在"
        '在所有已采样未来中都无已测接触且完成任务的共同机动，'
        f"零残差本身满足该条件的有{action_summary['complete_groups_with_zero_residual_common_success']}组；"
        f"{action_summary['complete_groups_with_common_success_beyond_zero']}组需要其他候选才能共同成功。"
        f"{action_summary['complete_groups_with_each_future_success_but_no_common_action']}组是每个未来分别有成功机动，"
        '但没有共同候选；'
        f"{action_summary['complete_groups_without_success_in_at_least_one_future']}组至少一个采样未来在六候选内没有成功机动。", '',
        '这些交集是离线标签诊断，未选择或更新在线策略。共同候选只覆盖已采样未来和固定后续策略，'
        '不能称为持续安全集；交集为空也不能证明其他动作、其他反馈策略或真实动力学下不可避免。'
        '存在共同成功候选时，精确后果歧义并不必然要求知道未来才能改善这一有限候选决策。', '',
        f'完整等价组、标签冲突来源及哈希：`{args.output.as_posix()}`。']
    args.report.parent.mkdir(parents=True, exist_ok=True)
    assert not args.report.exists(), 'Preserve earlier diagnosis reports.'
    args.report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(**receipt, binary_summaries=summaries), flush=True)


if __name__ == '__main__':
    main()
