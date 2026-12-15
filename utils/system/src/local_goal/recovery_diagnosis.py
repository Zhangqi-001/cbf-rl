"""Summarize saved finite recovery probes without changing a controller."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .common import ROOT, csv_write, read, save, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    receipt = read(args.probe/'receipt.json')
    assert not receipt['target_truth_used_for_probe'] and not receipt['independent_test_loaded']
    rows = list(csv.DictReader((args.probe/'states.csv').open(encoding='utf-8')))
    details = []
    for r in rows:
        tag = f"{r['case_id']}_{r['method']}_{r['profile']}_{int(r['tick']):03d}"
        path = args.probe/f'{tag}.npz'
        d = np.load(path)
        margins, x, u = d['margins'], d['path'], d['inputs']
        rest = (x[-1, :, 3] == 0.) & (u[-1, :, 0] <= 0.)
        st, dy = margins[:, :, 0].min(0), margins[:, :, 1].min(0)
        static_valid = (st >= -1e-6) & rest
        assert int(d['valid'].sum()) == int(r['finite_candidates'])
        details.append(dict(case_id=r['case_id'], method=r['method'], profile=r['profile'],
            tick=int(r['tick']), time_s=float(r['time_s']), candidates=len(rest),
            original_scope=r['original_scope'], original_selected_finite=r['original_selected_finite']=='True',
            static_rest_candidates=int(static_valid.sum()), finite_candidates=int(d['valid'].sum()),
            best_dynamic_given_static_rest=float(dy[static_valid].max()) if static_valid.any() else None,
            best_full_margin_given_rest=float(np.minimum(st, dy)[rest].max()) if rest.any() else None,
            best_static_given_rest=float(st[rest].max()) if rest.any() else None,
            source_array=path.as_posix(), source_array_sha256=sha(path)))
    bad = [r for r in details if r['original_scope']=='best_effort_no_valid_backup']
    assert bad
    contacts_root = ROOT/'diagnosis/v4_supported_key_contacts'
    contacts = read(contacts_root/'contact_events.json')
    one_shot_sources = sorted((ROOT/'branches/key').glob('f2_620_target_*.json'))
    one_shot_rows = [r for source in one_shot_sources for r in read(source)]
    assert len(one_shot_sources) == 5 and len(one_shot_rows) == 55
    assert all(r['success'] for r in one_shot_rows)
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output/'constraint_components.csv', details)
    summaries = []
    for method in sorted({r['method'] for r in details}):
        rr = [r for r in details if r['method']==method]
        bb = [r for r in bad if r['method']==method]
        summaries.append(dict(method=method, sampled_states=len(rr), best_effort_states=len(bb),
            static_rest_available=sum(r['static_rest_candidates'] > 0 for r in bb),
            finite_recovered=sum(r['finite_candidates'] > 0 for r in bb)))
    summary = dict(states=len(details), layout_groups=receipt['maps'], candidate_trajectories=sum(r['candidates'] for r in details),
        sampled_best_effort_states=len(bad), recovered_best_effort_states=sum(r['finite_candidates'] > 0 for r in bad),
        groups=summaries, historical_one_shot_620_successes=sum(r['success'] for r in one_shot_rows),
        historical_one_shot_620_branches=len(one_shot_rows),
        not_a_physical_unavoidability_proof=True, not_a_closed_loop_gain=True)
    save(args.output/'summary.json', summary)
    figures(details, contacts, args.output)
    sources = [args.probe/'receipt.json', args.probe/'states.csv', args.probe/'summary.json',
        contacts_root/'receipt.json', contacts_root/'contact_events.json', *one_shot_sources]
    save(args.output/'receipt.json', dict(sources={p.as_posix():sha(p) for p in sources},
        source_module_sha256=sha(Path(__file__)), independent_test_loaded=False, policy_updates=0,
        constraint_array_hashes={r['source_array']:r['source_array_sha256'] for r in details}))
    lines = ['# 恢复动作库与约束失效诊断', '',
        f"在两个历史开发布局511、620中，对两种修订价值策略、两组共同延迟的8条已保存轨迹，"
        f"选取{len(details)}个合法状态快照。相邻快照、同地图方法及延迟重复不作为独立布局。"
        f"每状态检查{details[0]['candidates']}条输入受限候选，共{summary['candidate_trajectories']}条有限预测轨迹；"
        '这些不是新增导航回合或RL训练物理步。', '',
        '## 输入与检查', '',
        '仅使用静态几何、保存的合法支持边、显露标记、自车状态和已承诺输入。'
        '上一物理步结束的支持与状态对应下一控制边界，已承诺输入先执行一拍，候选从之后生效。'
        '自车状态及承诺输入逐状态与下一保存记录核对，幅值和变化率约束全部检查。'
        '隐藏目标真实位置、真实后续轨迹和随机种子不参与候选生成、检查或选择。'
        '源轨迹包含的真值仅在另一个离线接触分类中用于解释失败。', '',
        '106条新候选由5种速度、7种转向偏置、3种持续时间和制动构成；另复用已有Stage3D的63条机动。'
        '已有QP首输入槽取当前承诺输入，不重新求一个新QP；这里只比较候选覆盖。'
        '沿用原制动时刻、4.6s后续预测、静止末端、车体包络、动态占用、安全边界和区间覆盖。'
        '实际占用更新与执行器没有修改，也未将这些预测接入当前独立实验。', '',
        '## 结果', '',
        f"原执行范围为无有效备用的抽样状态共{len(bad)}个，扩大候选库后完整窗口可行状态仍为"
        f"{summary['recovered_best_effort_states']}。单独106候选的先行诊断也没有恢复这些状态。"
        '这排除了所测试两组有限库的简单覆盖修复，但不证明任意可执行控制或反馈策略都不存在。', '',
        '| 方法 | 抽样状态 | 其中无备用 | 有静态可行停车分支 | 恢复完整窗口可行 |',
        '|---|---:|---:|---:|---:|']
    lines += [f"| {r['method']} | {r['sampled_states']} | {r['best_effort_states']} | "
        f"{r['static_rest_available']} | {r['finite_recovered']} |" for r in summaries]
    lines += ['', '620适配编码器策略在17.0s的169条候选中，有111条满足静态与停车条件，'
        '这些候选的最好完整动态间隙仍为−1.26312m。原轨迹自约12.9s停车，21.1362s发生动态接触；'
        '单凭停车或静态无碰撞不能定义动态安全终态。冻结编码器策略在16.7s尚有3条静态停车可行候选，'
        '但均不满足动态全窗口；到18.1s，这一有限库连静态停车候选也没有，最终以0.62m/s发生静态接触。'
        '最差约束会随姿态、执行历史和支持更新变化，不能将两个失败归为同一原因。', '',
        '离线批量检查的耗时不等于在线完整执行链；图中概率、显露与接触不混作形式证书。'
        '每个快照均使用同一时刻的合法支持预测未来，没有假设未来一定收到有利观测。', '',
        '## 技术决策', '',
        '当前证据不支持把七分支简单扩充为169分支就投入新Actor训练。'
        '优先在进入恢复失效区域之前建立可维持的反馈恢复条件，并单独研究后续观测可缩小支持时的闭环分支。'
        '这些条件若仍只有有限时域，应保持有限时域表述。'
        '还须处理训练中“一次机动后回到冻结策略”与部署中“反复重选机动”的后续策略差异；'
        '旧620单次机动分支全部任务成功，而反复选择的两修订策略均失败，提示局部后果标签不能直接当成部署策略的长期价值。'
        '由于状态分布与部分动作库也不同，该对比是机制线索，尚不能独立归因。'
        '参考策略的准确动作价值在充分状态等条件下可以用于策略改进；不能把反复重选本身判为错误。'
        '这里需核查的是有限观测下的价值误差、后续策略、实际执行与分布变化是否共同满足改进所需条件。', '',
        f"指标、候选完整轨迹与边界数组：`{args.probe.as_posix()}`；"
        f"约束分解及图：`{args.output.as_posix()}`。入口：`python -m src.local_goal.recovery_probe`、"
        '`python -m src.local_goal.recovery_diagnosis`。']
    Path('research/LOCAL_GOAL_RECOVERY_LIBRARY_DIAGNOSIS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(summary, flush=True)


def figures(rows, contacts, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial', 'font.size':8, 'axes.spines.top':False,
        'axes.spines.right':False, 'pdf.fonttype':42, 'svg.fonttype':'none'})
    methods = ['masked_v4_supported_selector', 'masked_v4_adapted_selector']
    for gray in [False, True]:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), layout='constrained')
        for col, method in enumerate(methods):
            rr = [r for r in rows if r['case_id']=='f2_620_target' and r['method']==method and r['profile']=='trace_frozen']
            rr.sort(key=lambda r:r['tick'])
            tt = [r['time_s'] for r in rr]
            st, full = axes[0, col], axes[1, col]
            color = '.15' if gray else '#0072B2'
            st.plot(tt, [r['static_rest_candidates'] for r in rr], 'o-', color=color, ms=2.2, lw=1, label='Static + rest')
            st.plot(tt, [r['finite_candidates'] for r in rr], 's--', color='.55' if gray else '#D55E00', ms=2.2, lw=1,
                label='Static + dynamic + rest')
            full.plot(tt, [np.nan if r['best_dynamic_given_static_rest'] is None else r['best_dynamic_given_static_rest'] for r in rr],
                'o-', color=color, ms=2.2, lw=1)
            full.axhline(0, color='.4', lw=.7)
            contact = next(r for r in contacts if r['method']==method and r['profile']=='trace_frozen')
            first = contact['first_no_backup_s']
            for ax in [st, full]:
                ax.axvline(first, color='.5', lw=.8, ls=':', label='First no backup' if ax is full else None)
                ax.set_xlabel('Time (s)')
            st.set_ylim(-5, 174)
            st.set_ylabel('Feasible candidates / 169')
            full.set_ylabel('Best dynamic margin (m)\namong static-rest candidates')
            st.set_title(('a  ' if col==0 else 'b  ')+('Frozen value encoder' if col==0 else 'Adapted value encoder'))
            full.set_title(('c  ' if col==0 else 'd  ')+'Finite-horizon recovery loss')
            st.legend(frameon=False, fontsize=7, loc='upper right')
            full.legend(frameon=False, fontsize=7, loc='upper right')
        suffix='_grayscale' if gray else ''
        for extension in ['png','pdf','svg']:
            fig.savefig(folder/f'620_recovery_constraints{suffix}.{extension}', dpi=400, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
