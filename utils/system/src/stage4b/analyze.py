"""Compute final results from completed saved episodes; never fill missing jobs."""
import csv,gzip,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,csv_write,sha

def avg(rows,key):
    values=[float(z[key]) for z in rows if z.get(key) is not None]
    return float(np.mean(values)) if values else None

def aggregate(rows):
    return dict(n=len(rows),success=sum(z['success'] for z in rows),contacts=sum(z['collision_class']=='geometric_contact' for z in rows),
        flags=sum(z['collision'] for z in rows),risk_only=sum(z['collision_class']=='conservative_flag_only' for z in rows),
        unresolved=sum(z['collision_class']=='unresolved_flag' for z in rows),timeouts=sum(z['timeout'] for z in rows),
        waiting_s=avg(rows,'waiting_s'),success_time_s=avg([z for z in rows if z['success']],'sim_s'),
        tv_per_m=avg(rows,'tv_per_m'),no_backup_steps=sum(z['no_valid_backup_steps'] for z in rows),
        continuation_failures=sum(z['continuation_failures'] for z in rows),
        accepted=sum(z['planner_accepted'] for z in rows),control_steps=sum(z['steps'] for z in rows),
        no_backup_per_100_steps=100*sum(z['no_valid_backup_steps'] for z in rows)/sum(z['steps'] for z in rows),
        mean_actor_ms=avg(rows,'mean_actor_ms'),mean_value_selection_ms=avg(rows,'mean_value_selection_ms'))

def comparisons(rows):
    groups=defaultdict(dict)
    for z in rows:groups[(z['evaluation_split'],z['profile'],z['method'])][z['case_id']]=z
    out=[];rng=np.random.default_rng(194407)
    for split,profile,method in list(groups):
        if method not in ['plain_sac_matched','qcrac_sac','frozen_sac_recoursescorer','scorer_no_task','scorer_no_queue']:continue
        for ref in ['frozen_sac','plain_sac_matched','intervention_only_sac']:
            if method==ref:continue
            a=groups[(split,profile,method)];b=groups.get((split,profile,ref),{})
            ids=sorted(set(a)&set(b))
            if not ids:continue
            maps=defaultdict(list)
            for key in ids:maps[a[key]['seed']//2].append(key)
            cluster=list(maps);deltas=[]
            if split=='independent':
                for _ in range(3000):
                    sample=[key for i in rng.integers(len(cluster),size=len(cluster)) for key in maps[cluster[i]]]
                    deltas.append(np.mean([int(a[k]['success'])-int(b[k]['success']) for k in sample]))
            common=[k for k in ids if a[k]['success'] and b[k]['success']]
            newwin=[k for k in ids if a[k]['success'] and not b[k]['success']]
            lost=[k for k in ids if b[k]['success'] and not a[k]['success']]
            out.append(dict(split=split,profile=profile,method=method,reference=ref,configs=len(ids),maps=len(cluster),
                success_delta=sum(a[k]['success']-b[k]['success'] for k in ids),new_success_ids=newwin,lost_success_ids=lost,
                contact_delta=sum(int(a[k]['collision_class']=='geometric_contact')-int(b[k]['collision_class']=='geometric_contact') for k in ids),
                success_rate_difference=float(np.mean([int(a[k]['success'])-int(b[k]['success']) for k in ids])),
                map_bootstrap_95ci=np.percentile(deltas,[2.5,97.5]).tolist() if deltas else None,
                common_success_n=len(common),common_success_tv_per_m_method=avg([a[k] for k in common],'tv_per_m'),
                common_success_tv_per_m_reference=avg([b[k] for k in common],'tv_per_m'),
                mean_wait_delta=avg([a[k] for k in ids],'waiting_s')-avg([b[k] for k in ids],'waiting_s')))
    return out

def training_episodes(method):
    folder=ROOT/'models'/method;progress=[json.loads(s) for s in (folder/'optimizer.jsonl').read_text().splitlines()]
    rows=[];cumulative=defaultdict(int)
    for path in sorted((folder/'transitions').glob('*.jsonl.gz')):
        worker=int(path.name.split('_')[0].replace('worker',''));length=0;reward=0;waiting=0;last=None
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                z=json.loads(line);length+=1;reward+=z['task_reward'];waiting+=int(z['state_after'][3]<.1);last=z
        if last is None:continue
        cumulative[worker]+=length
        approximate=next((r['physical_steps'] for r in progress if r['workers'][worker]>=cumulative[worker]),400000)
        rows.append(dict(method=method,worker=worker,case_seed=last['case_seed'],length=length,task_reward=reward,
            success=last['success'],collision_flag=last['collision'],timeout=last['timeout'],waiting_s=waiting*.1,
            cumulative_worker_step=cumulative[worker],approximate_global_step=approximate,
            censored=not (last['success'] or last['collision'] or last['timeout'])))
    csv_write(folder/'episodes.csv',rows);return rows

def main():
    for split in ['development','independent']:
        assert (ROOT/'evaluation'/split/'completed.json').exists(),f'{split} incomplete'
    cfg=read('configs/stage4b.json');rows=[]
    for split in ['development','independent']:
        group=[dict(read(p),evaluation_split=split) for p in sorted((ROOT/'evaluation'/split).glob('*/rows/*.json'))]
        expected=2*8*(len(cfg['stage4b_test_cases']) if split=='independent' else len(cfg['development_cases']))
        assert len(group)==expected,(split,len(group),expected)
        assert len({(z['case_id'],z['method'],z['profile']) for z in group})==len(group)
        rows+=group
    csv_write(ROOT/'summary.csv',rows)
    reused=sum(bool(z.get('imported_from')) for z in rows)
    fresh=len(rows)-reused
    save(ROOT/'evaluation_accounting.json',dict(unified_comparison_rows=len(rows),
        newly_executed_controlled_rows=fresh,reused_historical_development_rows=reused,
        independent_rows=sum(z['evaluation_split']=='independent' for z in rows),
        key_episodes=read(ROOT/'evaluation/key/completed.json')['episodes'],
        historical_baseline_policy_training_steps=200000,
        matched_formal_training_steps_per_variant=400000))
    groups=defaultdict(list)
    for z in rows:groups[(z['evaluation_split'],z['profile'],z['method'])].append(z)
    aggregates=[dict(split=k[0],profile=k[1],method=k[2],**aggregate(v)) for k,v in sorted(groups.items())]
    csv_write(ROOT/'aggregate.csv',aggregates);paired=comparisons(rows);save(ROOT/'paired_comparisons.json',paired)
    tests=[z for z in rows if z['evaluation_split']=='independent'];pair_groups=defaultdict(dict)
    for z in tests:pair_groups[(z['profile'],z['method'],z['seed']//2)][z['seed']%2]=z
    presence=[]
    for (profile,method,layout),data in pair_groups.items():
        if len(data)!=2:continue
        presence.append(dict(profile=profile,method=method,layout=layout,absent_success=data[0]['success'],present_success=data[1]['success'],
            absent_contact=data[0]['geometric_contact'],present_contact=data[1]['geometric_contact'],
            absent_wait=data[0]['waiting_s'],present_wait=data[1]['waiting_s']))
    csv_write(ROOT/'presence_pairs.csv',presence)
    dataset=read(ROOT/'recourse_data/completed.json');quality=read(ROOT/'recourse_data/quality.json')
    branches=read(ROOT/'branch_outcomes/analysis.json');branch_receipt=read(ROOT/'branch_outcomes/completed.json')
    assert branch_receipt['episodes']==48 and branch_receipt['baseline_parity_checks']==8
    value=read(ROOT/'models/recourse/receipt.json');value_noq=read(ROOT/'models/recourse_no_queue/receipt.json')
    validation=np.load(ROOT/'models/recourse/validation_predictions.npz')
    validation_counts=[np.bincount(validation['truth'][:,j].astype(int),minlength=2).tolist() for j in range(3)]
    train={m:read(ROOT/'models'/m/'run.json') for m in ['plain_sac_matched','qcrac_sac']}
    for m,z in train.items():assert z['physical_steps']==400000 and z['updates']==397952 and z['parameters_finite'] and z['device']=='cuda'
    episode_counts={m:len(training_episodes(m)) for m in train}
    save(ROOT/'analysis.json',dict(aggregates=aggregates,paired=paired,data=dataset,data_quality=quality,
        validation_class_counts=validation_counts,value=value,value_no_queue=value_noq,
        closed_loop_single_request_diagnostics=branches,diagnostic_episodes=branch_receipt['episodes'],
        newly_executed_controlled_rows=fresh,reused_historical_development_rows=reused,
        training=train,training_episodes=episode_counts,evaluation_rows=len(rows),control_steps=sum(z['steps'] for z in rows)))
    lines=['# Stage4B 实验报告','',f'实际分支数据：{dataset["states"]} 个决策状态、{dataset["branches"]} 条候选分支。普通匹配 SAC 与 QCRAC 各完成 400000 个真实物理步、397952 次更新，均使用 CUDA；短测另行保存，不计入正式预算。','',
        '历史 113 配置为开发/回归集；新测试为提前冻结的 72 地图、120 配置，含 48 个目标有/无配对地图。两组固定服务脚本不进入在线特征。全部评价权重固定，评价更新次数为零。',
        f'统一比较共 {len(rows)} 条记录，其中本轮新执行 {fresh} 回合，完整关键轨迹核对后复用历史开发基线 {reused} 回合；关键案例与真实墙钟另计。独立测试全部为本轮新运行。','',
        '## 统一对照','',
        '| 集合 | 延迟脚本 | 方法 | n | 成功 | 实体接触 | 仅风险标记 | 超时 | 平均等待s | 成功通行s | 无备用/100步 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for z in aggregates:
        time='NA' if z['success_time_s'] is None else f'{z["success_time_s"]:.2f}'
        lines.append(f'| {z["split"]} | {z["profile"]} | {z["method"]} | {z["n"]} | {z["success"]} | {z["contacts"]} | {z["risk_only"]} | {z["timeouts"]} | {z["waiting_s"]:.2f} | {time} | {z["no_backup_per_100_steps"]:.2f} |')
    lines+=['','## 匹配归因','',
        '下面使用相同配置配对，独立测试的区间按地图聚类 bootstrap（3000次），同图的目标存在/不存在不作为独立地图。历史仅干预成本、旧恢复引导各训练 200000 步，属于历史方法；本轮普通匹配组与 QCRAC 的 400000 步预算才构成额外训练预算对照。','',
        '| 集合 | 脚本 | 方法/参考 | 净新增成功 | 接触差 | 成功率差95%区间 | 共同成功n | TV/m（方法/参考） | 等待差s |',
        '|---|---|---|---:|---:|---|---:|---|---:|']
    for z in paired:
        if z['method'] not in ['qcrac_sac','frozen_sac_recoursescorer']:continue
        ci='开发集，不作独立推断' if z['map_bootstrap_95ci'] is None else str([round(v,4) for v in z['map_bootstrap_95ci']])
        tv='NA' if z['common_success_tv_per_m_method'] is None else f'{z["common_success_tv_per_m_method"]:.3f}/{z["common_success_tv_per_m_reference"]:.3f}'
        lines.append(f'| {z["split"]} | {z["profile"]} | {z["method"]}/{z["reference"]} | {z["success_delta"]} | {z["contact_delta"]} | {ci} | {z["common_success_n"]} | {tv} | {z["mean_wait_delta"]:.2f} |')
    lines+=['','## 四头拟合与候选排序','',
        f'网络参数量 {value["parameters"]}，训练/分组验证分支 {value["training_rows"]}/{value["validation_rows"]}。三分类头正负计数：{value["class_counts"]}。',
        f'验证 AUC：{value["validation_auc"]}；可行正类 AUPRC：{value["validation_auprc"]}；不可行少数类 AUPRC：{value["validation_unsafe_auprc"]}。',
        f'最终验证任务 MAE={value["history"][-1]["task_mae"]:.4f}；学习排序遗憾={value["history"][-1]["ranking_regret"]:.4f}；原动作遗憾={value["history"][-1]["baseline_regret"]:.4f}。',
        f'验证分支三分类头负/正计数：{validation_counts}。去队列模型任务MAE={value_noq["history"][-1]["task_mae"]:.4f}，排序遗憾={value_noq["history"][-1]["ranking_regret"]:.4f}。',
        f'候选任务标签平均极差={value["candidate_task_spread_mean"]:.4f}，极差大于0.02的状态比例={value["fraction_states_task_spread_gt_002"]:.3f}。这些是有限合法模型标签的预测精度，不是实际接触预测精度。','',
        f'数据覆盖{quality["unique_scene_configurations"]}个训练场景配置、{quality["unique_map_seeds"]}个地图seed，与独立测试地图重叠为0。同状态候选的前缀/窗口/接续二值标签出现差异的比例为{quality["fraction_states_with_classification_disagreement"]}；安全层使多数候选的安全标签同质，不能只凭跨状态高AUC认定已学会动作方向。',
        f'采集状态中速度低于0.1m/s占{quality["zero_speed_fraction"]:.2%}，已合法显露目标占{quality["observed_detection_fraction"]:.2%}，派发时由反馈控制接管占{quality["feedback_at_dispatch_fraction"]:.2%}；速度四分位数为{quality["speed_quantiles_m_s"]}m/s。',
        '首版逐分支点回归的最终验证排序遗憾0.02227，差于原动作0.01967；仅依据分组验证加入同状态候选任务差值监督后冻结正式价值模型。开发权重、训练历史及修订源码均保留，未据独立测试调整该模型。','',
        '去任务头与去队列时效消融均见统一表，为冻结 Actor 排序器消融；未将其写成完整 SAC 重训消融。','',
        '## 证据与解释','',
        '完整逐配置记录见 summary.csv，配对新增/丢失成功与聚类区间见 paired_comparisons.json，目标存在/不存在配对见 presence_pairs.csv。四个关键案例的逐时刻请求、物理输入、显露和停车信息位于 evaluation/key/*/traces；候选预测与有限模型标签另见 key_candidate_rankings.json。','',
        '训练回放为真实派发边界的半马尔可夫区间，请求与实际输入分别保存。无备用、前缀通过和跨窗口接续失败均不直接解释为碰撞或永久安全。主安全执行层是原有限时域过滤与反馈分支，本轮没有新增形式安全证明。']
    action_diag=read(ROOT/'validation_action_ranking.json')
    ranking_all=next(z for z in action_diag if z['model']=='recourse' and z['subset']=='all')
    ranking_informative=next(z for z in action_diag if z['model']=='recourse' and z['subset']=='task_spread_gt_002')
    lines+=['','## 动作条件化信号诊断','',
        f'分组验证共{ranking_all["states"]}状态，预测的候选任务差值与有限标签差值相关系数为{ranking_all["candidate_task_difference_correlation"]:.4f}。其中任务标签极差大于0.02的{ranking_informative["states"]}状态，差值相关系数为{ranking_informative["candidate_task_difference_correlation"]:.4f}，无阈值排序遗憾为{ranking_informative["learned_unconditional_argmax_regret"]:.5f}，原动作为{ranking_informative["original_regret"]:.5f}。',
        f'固定0.035门槛在这批验证状态上的替换比例为{ranking_all["gated_action_change_rate"]:.2%}，门槛后遗憾为{ranking_all["gated_selection_regret"]:.5f}。该分析只读取已冻结的验证预测，不读取独立测试，不据此修改本轮权重或门槛。',
        '安全分类头主要拟合不同状态的可行性，后置安全过滤又使同状态各请求的标签趋同。因此高跨状态AUC、低平均任务误差和小幅无门槛排序改善，不足以证明具有可用于Actor优化的动作优势信号。验证候选含已声明的微小扰动，与在线固定六候选不同，在线替换数以逐回合记录为准。']
    main_pairs=[z for z in paired if z['split']=='independent' and z['method']=='qcrac_sac']
    dominance=all(z['success_delta']>=0 and z['contact_delta']<=0 for z in main_pairs) and any(z['success_delta']>0 for z in main_pairs)
    strong=dominance and all(z['map_bootstrap_95ci'][0]>0 for z in main_pairs)
    conclusion=('QCRAC在两组延迟下相对冻结、相同预算普通SAC与历史仅干预成本方法均有正向配对成功增益，地图聚类区间也支持该增益。仍需必要训练重复和完整训练消融确认稳定性。' if strong else
        'QCRAC出现方向一致的配对增益，但地图聚类区间尚未同时排除零增益，暂不能据此确立独有性能贡献。' if dominance else
        'QCRAC未形成同时稳定优于冻结SAC、相同预算普通SAC和历史仅干预成本方法的闭环证据，当前保留冻结SAC为主基线。')
    lines+=['','## 当前判断','',conclusion]
    lines+=['','## 单请求分支的真实闭环后果','',
        '以下为四个开发案例的两个合法派发状态、每状态6个候选，共48个完整闭环。只改变该次请求，随后继续冻结策略；实体接触按原审计计算。8个原动作分支均核对完整实际轨迹。它们用于诊断有限预测分数与真实任务后果的对应，不作为独立测试或持续安全的最优反事实。','',
        '| 配置 | 派发tick | 状态 | 评分选择 | 评分增量 | 原动作成功/接触 | 选择动作成功/接触 | 请求实际应用步 | 可成功候选 |',
        '|---|---:|---|---:|---:|---|---|---:|---|']
    for z in branches:
        lines.append(f'| {z["case_id"]} | {z["probe_tick"]} | {z["phase"]} | {z["predicted_selected"]} | {z["predicted_score_gain"]:.4f} | {int(z["baseline_success"])}/{int(z["baseline_contact"])} | {int(z["selected_success"])}/{int(z["selected_contact"])} | {z["selected_request_applied_steps"]} | {z["all_successful_candidates"]} |')
    route=next(z for z in branches if z['case_id']=='new4a_810005_1' and z['phase']=='early_route')
    narrow=next(z for z in branches if z['case_id']=='f2_620_target' and z['phase']=='early_route')
    lines+=['',
        f'810005早期状态存在真实可通行单请求分支{route["all_successful_candidates"]}：有限模型标签最高为候选{route["finite_label_best"]}，该分支成功={route["finite_label_best_success"]}；学习网络最高为候选{route["ungated_predicted_best"]}，该分支成功={route["ungated_best_success"]}。因此不能把未改变动作单独归因于0.035门槛，取消门槛也未使该点选择可通行分支。',
        f'620早期状态的有限模型标签最高为候选{narrow["finite_label_best"]}，完整闭环接触={narrow["finite_label_best_contact"]}。这说明短期有限标签本身与后续真实任务后果并不总一致；学习近似误差和标签时域限制应分别诊断。',
        '511的单次六方向请求均失败仅限定该候选集与随后冻结策略，不证明任意多步机动均不可避免。停车附近的未应用请求另由实际应用步数区分。完整对照仍以两组共同延迟、固定权重的逐配置结果为准。']
    audit_path=ROOT/'execution_audit.json'
    if audit_path.exists():
        audit=read(audit_path)
        assert len(audit)==2 and all(z['complete'] and z['physical_steps']==400000 for z in audit)
        lines+=['','## 请求与物理转移核对','',
            '从两组完整物理账本独立重建派发区间，核对请求身份、实际应用来源及区间折扣回报。区间事件计数不直接解释为该区间新请求的最终结果；来源ID支持跨派发追溯。','',
            '| 方法 | 物理步 | 回放区间 | 曾实际应用请求 | 下一派发后才应用 | 请求最大误差 | 折扣回报最大误差 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for z in audit:
            lines.append(f'| {z["method"]} | {z["physical_steps"]} | {z["replay_intervals"]} | {z["requests_ever_applied"]} | {z["applied_after_next_dispatch"]} | {z["maximum_request_identity_error"]:.2g} | {z["maximum_discounted_reward_error"]:.2g} |')
        lines+=['','训练预算在未结束回合处截断时，尾部不完整派发区间被删失，不写入有效回放；相应物理步仍保留并计入40万预算。完整计数及样例见 execution_audit.json。']
    (Path('research')/'STAGE4B_EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    novelty=Path('research/STAGE4B_NOVELTY_ASSESSMENT.md');text=novelty.read_text(encoding='utf-8').split('\n## 实测判断')[0]
    text=text.replace('当前为机制核对稿；性能贡献判断在闭环对照完成后填入。本轮工作名不代表已确立原创性。',
        '以下结合文献机制与本轮固定权重闭环对照判断贡献，工作名称不预先代表原创性。')
    novelty.write_text(text+'\n## 实测判断\n\n'+conclusion+'\n\n具体分母和配对差异见 STAGE4B_EXPERIMENT_REPORT.md、aggregate.csv 与 paired_comparisons.json。\n',encoding='utf-8')
    save(ROOT/'scientific_conclusion.json',dict(joint_dominance=dominance,all_map_ci_positive=strong,conclusion=conclusion,
        complete_sac_ablations=False,formal_training_repeats=1,independent_test_used_for_selection=False))
    review=['# Stage4B PI复核','',conclusion,'',
        f'已完成 {dataset["states"]} 状态/{dataset["branches"]} 分支、800000 正式物理步、795904 更新；统一比较 {len(rows)} 条记录，其中新运行 {fresh} 回合、复用历史开发基线 {reused} 回合。原始源码与结果未删除。',
        '训练预算、输入合法性、碰撞分类和超时定义保持可核对。历史200k方法不冒充400k匹配训练。',
        '下一步取决于排序器与Actor差异：排序器已有增益而联合Actor退化时优先处理策略优化/分布漂移；排序器也无增益时优先修正短期任务标签与分支同质化；不可用更多保守停车或无目的权重搜索代替解释。',
        '不自动进入下一阶段或扩大训练。MetaDrive与客户真实闭环作为后续独立验证，接口沿用现有真实数据文档与本轮队列时间戳定义。']
    Path('research/PI_REVIEW.md').write_text('\n\n'.join(review)+'\n',encoding='utf-8')
    save('research/PROJECT_STATUS.json',dict(stage='stage4b',status='analysis_completed_sync_pending',result_root=str(ROOT),
        formal_physical_steps=800000,actual_updates=795904,evaluation_episodes=len(rows),data_states=dataset['states'],
        data_branches=dataset['branches'],prior_stage_preserved=True,automatic_next_stage=False,scientific_conclusion=conclusion))
    print(json.dumps(dict(evaluation_episodes=len(rows),conclusion=conclusion),ensure_ascii=False))
if __name__=='__main__':main()
