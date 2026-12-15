"""Common held-map comparison after repairing absent contact supervision."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import ROOT, csv_write, read, save, sha
from .outcome_v3 import dataset, HEADS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--key-run', type=Path)
    args = parser.parse_args()
    split_path = Path('configs/local_goal_v4_branch_split.json')
    split = read(split_path)
    manifest = Path(split['data_manifest'])
    x, a, y, mask, maps = dataset(manifest)
    descriptors = np.asarray(read(manifest)['online_descriptors'], np.float32)
    compatible = np.max(abs(a-descriptors[None]), axis=(1, 2)) < 1e-6
    ids = np.flatnonzero(np.isin(maps, split['validation_maps']) & compatible)
    files = list(read(manifest)['files'])
    later = ROOT/'diagnosis/frozen_values_all_later_branches'
    old_order = {name:i for i,name in enumerate(read(later/'new_branches_manifest.json')['files'])}
    cached_ids = [old_order[files[i]] for i in ids]
    old_path = later/'masked_outcome_v3b_predictions.npz'
    old = np.load(old_path)
    assert np.array_equal(old['truth'][cached_ids], y[ids])
    assert np.array_equal(old['mask'][cached_ids], mask[ids])
    assert np.array_equal(old['maps'][cached_ids], maps[ids])
    predictions = [('original_v3',old['predictions'][cached_ids],old['choice'][cached_ids],
                    ROOT/'models/masked_outcome_v3b/receipt.json')]
    sources = {old_path.as_posix():sha(old_path),split_path.as_posix():sha(split_path)}
    for name in ['masked_outcome_v4_supported','masked_outcome_v4_adapted_encoder']:
        folder = ROOT/'models'/name
        path = folder/'validation_predictions.npz'
        data = np.load(path)
        assert np.array_equal(data['truth'], y[ids]) and np.array_equal(data['mask'], mask[ids])
        assert np.array_equal(data['maps'], maps[ids])
        predictions.append((name,data['prediction'].mean(0),data['choice'],folder/'receipt.json'))
        sources[path.as_posix()] = sha(path)
    truth = y[ids]
    assert mask[ids, :, 4].all()
    utility = truth[:, :, 7]-.75*np.maximum(truth[:, :, 4],truth[:, :, 6])
    utility -= .25*(1-truth[:, :, 0])+.10*(1-truth[:, :, 1])+.10*(1-truth[:, :, 2])
    online = np.flatnonzero(np.abs(descriptors[:,2]-1) < 1e-6)
    output = []
    args.output.mkdir(parents=True, exist_ok=True)
    for name,probability,choice,receipt_path in predictions:
        receipt = read(receipt_path)
        sources[receipt_path.as_posix()] = sha(receipt_path)
        metrics = {}
        for j,head in enumerate(HEADS[:7]):
            known = mask[ids, :, j].astype(bool)
            target = truth[:, :, j][known]
            scores = probability[:, :, j][known]
            positive = target.astype(bool)
            predicted = scores >= .5
            tp = int((predicted & positive).sum())
            fp = int((predicted & ~positive).sum())
            metrics[head] = dict(known=len(target), positives=int(positive.sum()),
                auc=float(roc_auc_score(target,scores)) if len(np.unique(target)) > 1 else None,
                auprc=float(average_precision_score(target,scores)) if positive.any() else None,
                brier=float(np.mean((target-scores)**2)), threshold=.5,
                recall=tp/int(positive.sum()) if positive.any() else None,
                precision=tp/(tp+fp) if tp+fp else None)
        selected = truth[np.arange(len(ids)), choice]
        row = dict(model=name, states=len(ids), maps=len(set(maps[ids])),
            checkpoint_sha256=receipt['checkpoint_sha256'], best_epoch=receipt['best_epoch'],
            epochs=receipt['epochs'], parameters=receipt['parameters'],
            trainable_parameters=receipt['trainable_parameters'], metrics=metrics,
            ranking_regret=float((utility[:,online].max(1)-utility[np.arange(len(ids)),choice]).mean()),
            original_action_regret=float((utility[:,online].max(1)-utility[:,0]).mean()),
            success_label_delta=int((selected[:,3]-truth[:,0,3]).sum()),
            contact_label_delta=int((selected[:,4]-truth[:,0,4]).sum()),
            stop_label_delta=int((selected[:,6]-truth[:,0,6]).sum()))
        output.append(row)
        np.savez_compressed(args.output/f'{name}_common_validation.npz',
            prediction=probability, choice=choice, truth=truth, mask=mask[ids], maps=maps[ids])
    save(args.output/'summary.json', output)
    key_rows = []
    if args.key_run is not None:
        done = read(args.key_run/'completed.json')
        assert done['complete_grid'] and not done['independent'] and done['policy_updates'] == 0
        key_rows = [read(p) for p in sorted(args.key_run.glob('*/rows/*.json'))]
        assert len(key_rows) == 16
        csv_write(args.output/'key_summary.csv', key_rows)
        sources[(args.key_run/'completed.json').as_posix()] = sha(args.key_run/'completed.json')
    lines = ['# 接触监督修复：共同开发验证与关键闭环', '',
        '原模型接触头在539条已知训练标签上只有负例。修订模型复用原始962状态/10582完整后续分支，'
        '不填补未知接触标签，训练/验证按地图隔离；训练811状态/113地图，验证151状态/13地图。'
        '训练387正例/4354负例，验证150正例/1511负例；正例分别来自10/4张地图。', '',
        '新验证地图均未出现在原419状态清单，因此可将原冻结模型与两种修订模型放在完全相同的151状态上比较。'
        '它们是训练生成器上的开发数据；修订模型按这一验证折选择epoch，不能视作独立测试。', '',
        '| 模型 | 接触AUC | AUPRC | 0.5阈值召回 | 排序遗憾 | 成功标签差 | 接触标签差 | 选择epoch |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in output:
        contact = row['metrics']['physical_contact']
        lines.append(f"| {row['model']} | {contact['auc']:.5f} | {contact['auprc']:.5f} | "
            f"{100*contact['recall']:.2f}% | {row['ranking_regret']:.5f} | {row['success_label_delta']:+d} | "
            f"{row['contact_label_delta']:+d} | {row['best_epoch']} |")
    lines += ['', '两种修订模型均为三成员、60000总参数、180 epoch、同一优化器和任务排序标准。'
        '第一种保留冻结状态编码器，第二种只适配价值网络内的编码器副本（可训练参数33504→60000），'
        '基础SAC权重不变。固定分类阈值0.5只作诊断，没有利用测试调整。'
        '正例占比150/1661=9.03%，接触AUPRC须结合这一基数解释。', '',
        '共同状态上的原动作排序遗憾为0.11050。预测改善仍未达到0.90目标，'
        '不能用补齐正例这一工程修复直接认定安全创新成立。未增加新的Actor训练物理步。']
    if key_rows:
        lines += ['', '## 四关键配置的两延迟闭环', '',
            '| 配置 | 方法 | 延迟 | 成功 | 接触 | 超时 | 结束s | 无备用步 |',
            '|---|---|---|---:|---:|---:|---:|---:|']
        for r in key_rows:
            lines.append(f"| {r['case_id']} | {r['method']} | {r['profile']} | {int(r['success'])} | "
                f"{int(r['geometric_contact'])} | {int(r['timeout'])} | {r['sim_s']:.1f} | {r['no_valid_backup_steps']} |")
        lines += ['', '这些是开发关键案例，不能替代113配置回归或新的未见布局评价。'
            '原独立测试的全部权重、规则与结果保持原样。']
        contact_root = ROOT/'diagnosis/v4_supported_key_contacts'
        if (contact_root/'receipt.json').exists():
            contacts = read(contact_root/'contact_events.json')
            lines += ['', '## 实体接触类型', '',
                '| 方法 | 延迟 | 类型 | 动态接触时刻s | 接触速度m/s | 结束静态间隙下界m |',
                '|---|---|---|---:|---:|---:|']
            for r in contacts:
                time = 'NA' if r['dynamic_contact_s'] is None else f"{r['dynamic_contact_s']:.4f}"
                speed = 'NA' if r['contact_speed_m_s'] is None else f"{r['contact_speed_m_s']:.4f}"
                lines.append(f"| {r['method']} | {r['profile']} | {r['contact_kind']} | {time} | {speed} | "
                    f"{r['final_dense_static_lower_gap_m']:.5f} |")
            lines += ['', '冻结编码器版本在620的两延迟中均发生静态/边界接触，末状态速度0.62m/s；'
                '适配编码器版本则于21.1362s发生动态实体接触，接触速度为零，距最后非零边界速度约8.2362s。'
                '四次接触的最终执行范围均为best_effort_no_valid_backup，已观测支持始终覆盖目标真值。'
                '这两种失效需要分别解释，不能将“仍有两次接触”误写成同一路径或同一几何原因。'
                '来源为保存轨迹的离线稠密几何核对；动态真值只用于事后分类。', '',
                '24条配对关键轨迹和图（含冻结SAC）：'
                '`results/local_goal_20261107/analysis/v4_repair_key_cases/`。']
            for name in ['receipt.json', 'contact_events.json', 'summary.json']:
                path = contact_root/name
                sources[path.as_posix()] = sha(path)
    lines += ['', f'可复现指标及来源：`{args.output.as_posix()}`；入口：`python -m src.local_goal.support_comparison`。']
    Path('research/LOCAL_GOAL_CONTACT_SUPERVISION_REPAIR.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    save(args.output/'receipt.json', dict(sources=sources, common_states=len(ids), common_maps=len(set(maps[ids])),
        heldout_from_prior_manifest=True, development_data=True, independent_test_loaded=False,
        policy_updates=0, original_frozen_test_changed=False, key_episodes=len(key_rows)))
    print([{k:r[k] for k in ['model','ranking_regret','success_label_delta','contact_label_delta']} |
        dict(contact_auc=r['metrics']['physical_contact']['auc']) for r in output], flush=True)


if __name__ == '__main__':
    main()
