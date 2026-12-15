"""Diagnose actual supervised classes and freeze a training-generator map split."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from .common import ROOT, read, save, sha
from .outcome_v3 import dataset, HEADS


def describe(y, masks, maps, ids):
    result = dict(states=len(ids), maps=len(set(maps[ids].tolist())), heads={})
    for j, head in enumerate(HEADS[:7]):
        known = masks[ids, :, j].astype(bool)
        positive = y[ids, :, j].astype(bool) & known
        result['heads'][head] = dict(known=int(known.sum()), positives=int(positive.sum()),
            negatives=int(known.sum()-positive.sum()),
            positive_states=int(positive.any(1).sum()),
            positive_maps=sorted(set(maps[ids][positive.any(1)].tolist())))
    return result


def alias_statistics(x, a, y, masks):
    # Exact float32 features and the same action/duration must have the same
    # deterministic prediction, even if their hidden evaluation futures differ.
    groups = defaultdict(list)
    for i in range(len(x)):
        for j in range(x.shape[1]):
            groups[x[i, j].tobytes()+a[i, j].tobytes()].append((i, j))
    aliases = [ids for ids in groups.values() if len(ids) > 1]
    result = {}
    for head_index in [3, 4, 6]:
        conflicts = 0
        minimum_errors = 0
        known_count = 0
        for ids in groups.values():
            labels = [int(y[i, j, head_index]) for i, j in ids if masks[i, j, head_index]]
            positive = sum(labels)
            negative = len(labels)-positive
            minimum_errors += min(positive, negative)
            known_count += len(labels)
            conflicts += int(positive > 0 and negative > 0)
        result[HEADS[head_index]] = dict(conflicting_input_action_groups=conflicts,
            known_labels=known_count, minimum_deterministic_lookup_errors=minimum_errors,
            empirical_lookup_error_floor=minimum_errors/known_count if known_count else None)
    return dict(repeated_input_action_groups=len(aliases),
        covered_input_action_records=sum(map(len, aliases)), heads=result,
        scope='empirical exact-input contradictions only; not a population Bayes-error bound or a held-out predictor')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--freeze-split', type=Path, required=True)
    args = parser.parse_args()
    old_manifest = ROOT/'models/masked_outcome_v3b/frozen_training_manifest.json'
    new_manifest = ROOT/'diagnosis/expanded_branch_snapshot_final_20261108/manifest.json'
    old_x, old_a, old_y, old_masks, old_maps = dataset(old_manifest)
    x, a, y, masks, maps = dataset(new_manifest)
    old_descriptors = np.asarray(read(old_manifest)['online_descriptors'], np.float32)
    descriptors = np.asarray(read(new_manifest)['online_descriptors'], np.float32)
    old_compatible = np.max(abs(old_a-old_descriptors[None]), axis=(1, 2)) < 1e-6
    compatible = np.max(abs(a-descriptors[None]), axis=(1, 2)) < 1e-6
    original = {name:describe(old_y, old_masks, old_maps, np.flatnonzero(ids)) for name,ids in [
        ('training',old_maps % 5 != 0), ('validation', (old_maps % 5 == 0) & old_compatible)]}
    assert original['training']['heads']['physical_contact']['known'] == 539
    assert original['training']['heads']['physical_contact']['positives'] == 0

    # New validation maps were absent from the entire earlier data manifest,
    # including its incompatible holdout. Labels here are development-only.
    eligible = set(maps.tolist())-set(old_maps.tolist())
    strata = defaultdict(list)
    for group in sorted(eligible):
        contact = bool((y[maps == group, :, 4]*masks[maps == group, :, 4]).any())
        strata[(group % 3, contact)].append(group)
    validation_maps = []
    for stratum, groups in sorted(strata.items()):
        ordered = sorted(groups, key=lambda group:hashlib.sha256(f'contact-support-v4-194541:{group}'.encode()).hexdigest())
        count = max(1, int(np.ceil(len(ordered)*.25)))
        validation_maps.extend(ordered[:count])
    validation_maps = sorted(validation_maps)
    training_maps = sorted(set(maps.tolist())-set(validation_maps))
    selection = np.isin(maps, validation_maps)
    revised = {name:describe(y, masks, maps, np.flatnonzero(ids)) for name,ids in [
        ('training',~selection), ('validation',selection & compatible)]}
    for fold in revised.values():
        contact = fold['heads']['physical_contact']
        assert contact['positives'] >= 10 and contact['negatives'] >= 10
        assert len(contact['positive_maps']) >= 2
    split = dict(data_manifest=new_manifest.as_posix(), data_manifest_sha256=sha(new_manifest),
        prior_manifest=old_manifest.as_posix(), prior_manifest_sha256=sha(old_manifest),
        training_maps=training_maps, validation_maps=validation_maps,
        stratification='map family and any known contact label; fixed SHA256 order; ceil(25%) of each new-map stratum',
        validation_maps_absent_from_entire_prior_manifest=True,
        class_support=revised, independent_test_loaded=False,
        scope='training-generator development split; post-collection stratification, not a new independent test')
    if args.freeze_split.exists():
        assert read(args.freeze_split) == split
    else:
        save(args.freeze_split, split)
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(original=original, revised=revised,
        expanded_aliases=alias_statistics(x, a, y, masks),
        sources={old_manifest.as_posix():sha(old_manifest),new_manifest.as_posix():sha(new_manifest)},
        split=args.freeze_split.as_posix(), split_sha256=sha(args.freeze_split),
        old_frozen_policy_changed=False, independent_test_loaded=False,
        finding='Original contact head received 539 known negatives and zero positives during fitting.')
    save(args.output/'receipt.json', result)
    lines = ['# 接触监督覆盖诊断与修订开发划分', '',
        '原八头模型的训练折有539条已知几何接触标签，全部为负例。3条正例来自验证折同一状态。'
        '因此原模型并未通过接触正例学习危险形态；零正例损失无法由类别权重补偿。'
        '原训练代码只检查样本总数，未检查各头类别支持，这是本轮发现的训练前置检查缺口。', '',
        '保留原权重、全部训练及正在进行的冻结测试。其结果仍是该已实现候选的有效性能记录，'
        '不能将其弱接触辨识解释为充分正例监督后的模型能力上限，也不能视为持续安全认证。', '',
        '| 版本 | 划分 | 状态 | 地图 | 已知接触标签 | 正例 | 正例状态 | 正例地图 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for version, folds in [('原冻结模型',original),('修订开发模型',revised)]:
        for name, fold in folds.items():
            contact = fold['heads']['physical_contact']
            lines.append(f"| {version} | {name} | {fold['states']} | {fold['maps']} | {contact['known']} | "
                f"{contact['positives']} | {contact['positive_states']} | {len(contact['positive_maps'])} |")
    lines += ['', '新模型复用已采集的962状态/10582分支，不补填4180条未知接触标签。'
        '从原419状态清单外的新地图按地图族和是否存在已知接触分层，使用固定哈希选择各层25%作为开发验证；'
        '所有同图动态实例、机动与延迟始终在同一折。该划分使用训练生成器标签，属于开发实验。', '',
        '修订训练必须在训练/验证两折各有至少10个正负标签及2张正例地图。'
        '先保持网络、预算和任务排序标准一致，以检验监督覆盖的影响，再由开发闭环判断下一步。'
        '它不会替换当前独立测试中的模型；后续正式泛化需要另设未查看测试。', '',
        f'证据：`{args.output.as_posix()}/receipt.json`；冻结划分：`{args.freeze_split.as_posix()}`。']
    Path('research/LOCAL_GOAL_CONTACT_SUPERVISION_DIAGNOSIS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(original=original['training']['heads']['physical_contact'],
        revised={k:v['heads']['physical_contact'] for k,v in revised.items()},
        aliases=result['expanded_aliases']), flush=True)


if __name__ == '__main__':
    main()
