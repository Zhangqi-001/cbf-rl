"""Diagnose frozen value rankings on sampled, observation-equivalent futures."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

from .common import csv_write, read, save, setup, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, required=True)
    parser.add_argument('--models', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    setup(False)
    import torch
    from .value import load_value
    torch.set_num_threads(1)
    receipt = read(args.diagnosis/'receipt.json')
    assert not receipt['independent_test_loaded']
    manifest = read(receipt['data_manifest'])
    groups = [r for r in read(args.diagnosis/'shared_actions.json') if r['contact_labels_complete']]
    decisions, summaries, sources = [], [], {}
    for path in args.models:
        model = load_value(path, 'cpu', require_gate=False)
        identity_path = path.parent/'data_identity.json'
        identity = read(identity_path)
        sources[path.as_posix()] = sha(path)
        sources[identity_path.as_posix()] = sha(identity_path)
        training_maps, validation_maps = set(identity['training_maps']), set(identity['validation_maps'])
        assert not training_maps & validation_maps
        model_descriptors = np.asarray(model.candidate_descriptors, dtype=np.float32)
        counters = defaultdict(lambda: defaultdict(int))
        for group in groups:
            source = group['sources'][0]
            assert sha(source) == manifest['files'][source]
            rows = read(source)
            descriptor = np.asarray([r['descriptor'] for r in rows], dtype=np.float32)
            descriptor[0, 2] = 12
            descriptor[:, 2] /= 12
            map_group = int(rows[0]['map_group'])
            split = ('training_maps' if map_group in training_maps else
                     'validation_maps' if map_group in validation_maps else 'later_development_maps')
            for key in ['all', split]:
                counters[key]['complete_groups'] += 1
            if descriptor.shape != model_descriptors.shape or not np.allclose(
                    descriptor, model_descriptors, rtol=0, atol=1e-6):
                for key in ['all', split]:
                    counters[key]['incompatible_candidate_library'] += 1
                continue
            online = np.asarray(group['online_candidates'])
            actions = np.clip(2*descriptor[online, :2], -1, 1).astype(np.float32)
            features = np.asarray(rows[0]['x'], dtype=np.float32)
            xx = torch.as_tensor(np.repeat(features[None], len(online), axis=0))
            with torch.inference_mode():
                scores = model.score(xx, torch.as_tensor(actions)).numpy()
            chosen = int(online[int(scores.argmax())])
            common = group['common_known_contact_free_success_candidates']
            chosen_common, baseline_common = chosen in common, 0 in common
            for key in ['all', split]:
                c = counters[key]
                c['evaluated_groups'] += 1
                c['groups_with_common_success'] += int(bool(common))
                c['selected_common_success'] += int(chosen_common)
                c['zero_residual_common_success'] += int(baseline_common)
                c['gained_common_success'] += int(chosen_common and not baseline_common)
                c['lost_common_success'] += int(baseline_common and not chosen_common)
            decisions.append(dict(model=path.parent.name, split=split, map_group=map_group,
                input_library_sha256=group['input_library_sha256'], selected_candidate=chosen,
                zero_residual_common_success=baseline_common, selected_common_success=chosen_common,
                common_success_candidates=common, scores=scores.tolist()))
        summaries.extend(dict(model=path.parent.name, split=split, **dict(values))
                         for split, values in counters.items())
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/'summary.json', summaries)
    csv_write(args.output/'summary.csv', summaries)
    save(args.output/'decisions.json', decisions)
    shutil.copy2(__file__, args.output/'source.py')
    save(args.output/'receipt.json', dict(sources=sources,
        diagnosis_receipt_sha256=sha(args.diagnosis/'receipt.json'), source_sha256=sha(__file__),
        independent_test_loaded=False, parameters_updated=0, physical_plant_steps=0,
        scope='offline candidate rankings on existing development labels; validation maps participated in epoch selection'))
    lines = ['', '## 冻结模型是否选中共同成功机动', '',
        '使用同一六候选库，直接运行已保存价值权重，不重训。按各权重原训练地图、开发验证地图及'
        '后采集地图分列；开发验证曾用于选epoch，不能称为独立测试。候选库不同的组单列排除。', '',
        '| 模型 | 地图角色 | 可比组 | 存在共同成功 | 模型选中 | 零残差选中 | 新增/失去共同成功 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['model']} | {r['split']} | {r.get('evaluated_groups',0)} | "
            f"{r.get('groups_with_common_success',0)} | {r.get('selected_common_success',0)} | "
            f"{r.get('zero_residual_common_success',0)} | "
            f"{r.get('gained_common_success',0)}/{r.get('lost_common_success',0)} |")
    lines += ['', '这里评估单次机动后继续冻结参考策略的已保存后果，不是反复重选策略的闭环结果。'
        '即使表内排序改进，也仍需检查后续策略一致性、实际执行与独立泛化。', '',
        f'逐组选择、模型哈希及原始分支来源：`{args.output.as_posix()}`。']
    old = args.report.read_text(encoding='utf-8')
    assert '## 冻结模型是否选中共同成功机动' not in old
    args.report.write_text(old.rstrip()+'\n'+'\n'.join(lines)+'\n', encoding='utf-8')
    print(summaries, flush=True)


if __name__ == '__main__':
    main()
