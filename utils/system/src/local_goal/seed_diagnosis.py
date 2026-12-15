"""Describe paired frozen-policy outcomes without fitting or selecting models."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from .common import csv_write, read, save, sha
from .seed_analysis import BASELINES, CANDIDATES, SEEDS


OUTCOMES = ['success', 'geometric_contact', 'timeout', 'conservative_flag_only']


def supplement(args):
    """Add observed contact subtypes to the already closed paired counts."""
    target = args.output/'contact_transition_summary.json'
    assert args.output.is_dir() and not target.exists()
    with (args.output/'paired_outcomes.csv').open(encoding='utf-8', newline='') as stream:
        pairs = list(csv.DictReader(stream))
    contacts = read(args.contacts/'contact_events.json')
    lookup = {(r['method'], r['profile'], r['case_id']): r for r in contacts}
    matrix, subtypes = Counter(), Counter()
    details = []
    for row in pairs:
        matrix[row['plain_outcome'], row['candidate_outcome']] += 1
        seed_index = SEEDS.index(int(row['seed']))
        for direction, own, other, method in [
            ('added', 'candidate_outcome', 'plain_outcome', CANDIDATES[seed_index]),
            ('removed', 'plain_outcome', 'candidate_outcome', BASELINES[seed_index])]:
            if row[own] != 'geometric_contact' or row[other] == 'geometric_contact':
                continue
            event = lookup[method, row['profile'], row['case_id']]
            subtypes[direction+'_'+event['contact_kind']] += 1
            subtypes[direction+'_stopped'] += int(event['stopped_at_contact'])
            details.append(dict(direction=direction, seed=int(row['seed']),
                profile=row['profile'], case_id=row['case_id'], map_group=row['map_group'],
                contact_kind=event['contact_kind'], stopped_at_contact=event['stopped_at_contact'],
                alternative_outcome=row[other], trace=event['trace']))
    aggregate = read(args.output/'aggregate.json')
    assert len(pairs) == aggregate['paired_episodes'] == 4800
    assert sum(r['direction'] == 'added' for r in details) == aggregate['added_contacts']
    assert sum(r['direction'] == 'removed' for r in details) == aggregate['removed_contacts']
    record = dict(contact_subtypes=dict(subtypes), transition_matrix=[dict(
        plain_outcome=bo, candidate_outcome=co, episodes=matrix[bo, co])
        for bo in OUTCOMES for co in OUTCOMES], independent_conditions_are_map_nested=True)
    save(target, record)
    csv_write(args.output/'changed_contact_details.csv', details)
    save(args.output/'contact_transition_receipt.json', dict(
        source_sha256=sha(__file__),
        paired_outcomes_sha256=sha(args.output/'paired_outcomes.csv'),
        contact_events_sha256=sha(args.contacts/'contact_events.json'),
        output_sha256=sha(target), policy_updates=0, model_selection=False))
    lines = ['', '## 配对结局与接触类型', '',
        '| 普通SAC结局 / 候选结局 | 成功 | 实体接触 | 超时 | 仅保守标记 |',
        '|---|---:|---:|---:|---:|']
    labels = ['成功', '实体接触', '超时', '仅保守标记']
    for bo, label in zip(OUTCOMES, labels):
        lines.append('| '+label+' | '+' | '.join(str(matrix[bo, co]) for co in OUTCOMES)+' |')
    lines += ['', f"候选新增接触中，动态接触{subtypes['added_dynamic_contact']}次、"
        f"静态/边界接触{subtypes['added_static_or_world_contact']}次；消除接触中分别为"
        f"{subtypes['removed_dynamic_contact']}次和{subtypes['removed_static_or_world_contact']}次。"
        f"新增和消除接触各有{subtypes['added_stopped']}、{subtypes['removed_stopped']}次在接触时已停车。"
        f"普通SAC超时转为候选成功{matrix['timeout', 'success']}次，普通SAC成功转为候选超时"
        f"{matrix['success', 'timeout']}次。"
        '这些是冻结比较的逐条件描述，不用于阈值或模型调整。']
    text = args.report.read_text(encoding='utf-8')
    assert '## 配对结局与接触类型' not in text
    args.report.write_text(text.rstrip()+'\n'+'\n'.join(lines)+'\n', encoding='utf-8')
    print(record, flush=True)


def outcome(row):
    active = [name for name in OUTCOMES if (
        row['collision_class'] == name if name == 'conservative_flag_only' else row[name])]
    assert len(active) == 1, (row['case_id'], row['method'], active)
    return active[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--contacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--supplement', action='store_true',
                        help='Append contact subtypes to an existing paired diagnosis; never overwrite results.')
    args = parser.parse_args()
    if args.supplement:
        supplement(args)
        return
    receipt = read(args.analysis/'receipt.json')
    assert receipt['policy_updates'] == 0 and not receipt['independent_test_model_selection']
    per_method = {name: {} for name in CANDIDATES + BASELINES}
    sources = read(args.analysis/'sources.json')
    used = {}
    for filename, digest in sources.items():
        row = read(filename)
        method = row['method']
        if method not in per_method:
            continue
        assert sha(filename) == digest
        key = row['profile'], row['case_id']
        assert key not in per_method[method]
        per_method[method][key] = row
        used[filename] = digest
    transitions, paired, summaries = [], [], []
    for seed, cm, bm in zip(SEEDS, CANDIDATES, BASELINES):
        cc, bb = per_method[cm], per_method[bm]
        assert cc.keys() == bb.keys() and len(cc) == 1600
        counts = Counter()
        for key in sorted(cc):
            c, b = cc[key], bb[key]
            assert c['latency_sha256'] == b['latency_sha256']
            assert c['map_group'] == b['map_group']
            co, bo = outcome(c), outcome(b)
            counts[bo, co] += 1
            paired.append(dict(seed=seed, profile=key[0], case_id=key[1],
                map_group=c['map_group'], plain_outcome=bo, candidate_outcome=co,
                plain_trace=b['trace'], candidate_trace=c['trace']))
        for bo in OUTCOMES:
            for co in OUTCOMES:
                transitions.append(dict(seed=seed, plain_outcome=bo,
                    candidate_outcome=co, episodes=counts[bo, co]))
        summaries.append(dict(seed=seed, paired_episodes=len(cc),
            gained_success=sum(n for (bo, co), n in counts.items() if co == 'success' and bo != co),
            lost_success=sum(n for (bo, co), n in counts.items() if bo == 'success' and bo != co),
            added_contacts=sum(n for (bo, co), n in counts.items() if co == 'geometric_contact' and bo != co),
            removed_contacts=sum(n for (bo, co), n in counts.items() if bo == 'geometric_contact' and bo != co),
            contacts_in_both=counts['geometric_contact', 'geometric_contact']))
    contact_rows = read(args.contacts/'summary.json')
    contact_groups = []
    fields = ['geometric_contacts', 'dynamic_contacts', 'static_or_world_contacts',
        'contacts_while_stopped', 'dynamic_contacts_after_detection',
        'contacted_episodes_with_uncovered_support', 'contacted_episodes_with_no_backup',
        'contacted_episodes_final_finite', 'conservative_flags_without_physical_contact',
        'physical_rate_violations', 'numeric_tolerance_exceedances']
    for group, methods in [('candidate', CANDIDATES), ('plain', BASELINES)]:
        selected = [r for r in contact_rows if r['method'] in methods]
        assert len(selected) == 3
        contact_groups.append(dict(group=group, episodes=sum(r['episodes'] for r in selected),
            **{field: sum(r[field] for r in selected) for field in fields},
            terminal_scope_counts=dict(sum((Counter(r['terminal_scope_counts']) for r in selected), Counter()))))
    assert all(r['contacted_episodes_with_no_backup'] == r['geometric_contacts'] and
        r['contacted_episodes_final_finite'] == 0 and
        r['contacted_episodes_with_uncovered_support'] == 0 for r in contact_groups)
    total = {field: sum(r[field] for r in summaries) for field in
        ['paired_episodes', 'gained_success', 'lost_success', 'added_contacts',
         'removed_contacts', 'contacts_in_both']}
    aggregate = read(args.analysis/'aggregate.json')
    assert total['gained_success'] - total['lost_success'] == (
        aggregate['candidate']['success'] - aggregate['plain']['success'])
    assert total['added_contacts'] - total['removed_contacts'] == (
        aggregate['candidate']['geometric_contact'] - aggregate['plain']['geometric_contact'])
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output/'paired_outcomes.csv', paired)
    csv_write(args.output/'transition_counts.csv', transitions)
    save(args.output/'per_seed.json', summaries)
    save(args.output/'aggregate.json', total)
    save(args.output/'contact_groups.json', contact_groups)
    save(args.output/'receipt.json', dict(source_rows=used,
        seed_analysis_receipt_sha256=sha(args.analysis/'receipt.json'),
        contact_summary_sha256=sha(args.contacts/'summary.json'),
        policy_updates=0, threshold_updates=0, model_selection=False,
        scope='descriptive frozen independent comparison; seeds and repeats nested in maps'))
    lines = ['# 三种子配对失效诊断', '',
        '每个训练种子1600个相同配置/延迟条件，三种子共4800对，嵌套于200个地图簇。'
        '本分析只分类已冻结结果，没有训练、阈值调整或模型选择。', '',
        '| 种子 | 新增成功 | 失去成功 | 新增实体接触 | 消除实体接触 | 双方均接触 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['seed']} | {r['gained_success']} | {r['lost_success']} | "
            f"{r['added_contacts']} | {r['removed_contacts']} | {r['contacts_in_both']} |")
    lines += ['', f"合计新增成功{total['gained_success']}、失去成功{total['lost_success']}，净增加"
        f"{total['gained_success']-total['lost_success']}次；新增接触{total['added_contacts']}、"
        f"消除接触{total['removed_contacts']}，净增加"
        f"{total['added_contacts']-total['removed_contacts']}次。总数相近不能解释为逐回合行为相同。", '',
        '| 方法组 | 回合 | 实体接触 | 动态接触 | 静态/边界接触 | 接触时停车 | 动态接触前已检测 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in contact_groups:
        lines.append(f"| {r['group']} | {r['episodes']} | {r['geometric_contacts']} | "
            f"{r['dynamic_contacts']} | {r['static_or_world_contacts']} | "
            f"{r['contacts_while_stopped']} | {r['dynamic_contacts_after_detection']} |")
    lines += ['',
        '停车取稠密几何接触时刻的速度≤10⁻⁶m/s，仅描述接触当时，不据此推断连续停车时长。'
        '两组全部接触回合都曾进入无有效备用阶段，接触时没有选中完整有限窗口可行分支。'
        '动态接触前已检测以及原合法支持未漏包真值，并不保证存在可执行的后续恢复。'
        '有限候选无解仍不构成物理不可避免性证明。', '',
        '成功、实体接触、超时和仅保守风险标记四类互斥闭合；后者继续作为任务失败保留，'
        '不计为实际几何接触。逐回合类别与轨迹路径见`paired_outcomes.csv`，'
        '完整4×4配对计数见`transition_counts.csv`。']
    args.report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(aggregate=total, contact_groups=contact_groups), flush=True)


if __name__ == '__main__':
    main()
