"""Build the final research reports from complete frozen grids only.

This does not select a policy or mark the open research goal complete.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

from .common import ROOT, csv_write, read, save, sha
from .comparison_figures import LABELS
from .seed_analysis import CANDIDATES, BASELINES


FINAL = Path('results/final/local_goal_20261108')
FIGURES = Path('results/final/figures/local_goal_20261108')


def percent(number, digits=2):
    return 'NA' if number is None else f'{100*number:.{digits}f}%'


def signed(number):
    return 'NA' if number is None else f'{100*number:+.2f}%'


def table(rows):
    lines = ['| 方法 | 回合 | 成功 | 实体接触 | 超时 | 无备用步/物理步 |',
             '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        nb = row['no_valid_backup_steps']
        lines.append(f"| {LABELS.get(row['method'], row['method'])} | {row['episodes']} | "
            f"{row['success']} ({percent(row['success_rate'])}) | "
            f"{row['geometric_contact']} ({percent(row['contact_rate'])}) | "
            f"{row['timeout']} | {'NA' if nb is None else nb}/{row['physical_steps']} |")
    return '\n'.join(lines)


def write_report(name, lines):
    path = Path('research')/name
    path.write_text('\n'.join(lines).rstrip()+'\n', encoding='utf-8')
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    completion = ROOT/'evaluation_queue/final_analysis/completed.json'
    reserved = ROOT/'wall/reserved_cpu_20261108'
    if args.wait:
        while not completion.exists() or not (reserved/'completed.json').exists():
            time.sleep(15)
    assert read(completion)['complete'], 'Finish all declared evaluations before writing final results.'
    independent = ROOT/'analysis/independent_all_methods'
    development = ROOT/'analysis/all_seed_development'
    seeds = ROOT/'analysis/independent_three_seed_matched'
    contacts = ROOT/'diagnosis/independent_all_seed_contacts'
    receipt = read(independent/'receipt.json')
    assert receipt['episodes'] == 20800 and receipt['map_groups'] == 200
    assert receipt['unique_configurations'] == 800 and len(receipt['methods']) == 13
    assert receipt['policy_updates'] == 0 and receipt['split'] == 'independent'
    assert read(development/'receipt.json')['split'] == 'development'
    seed_receipt = read(seeds/'receipt.json')
    assert len(seed_receipt['seeds']) == 3 and not seed_receipt['independent_test_model_selection']
    stats = read(independent/'summary.json')
    all_stats = {r['method']:r for r in stats if r['profile'] == r['target'] == 'all'}
    dev_stats = {r['method']:r for r in read(development/'summary.json')
                 if r['profile'] == r['target'] == 'all'}
    paired = read(independent/'paired.json')
    ablation_pair_path = ROOT/'analysis/continuation_ablations_v1/paired.json'
    ablation_paired = read(ablation_pair_path)
    aggregate = read(seeds/'aggregate.json')
    intervals = read(seeds/'crossed_intervals.json')
    common = read(seeds/'common_success.json')
    paired_diagnosis_root = ROOT/'diagnosis/independent_three_seed_paired_20261108'
    paired_diagnosis = read(paired_diagnosis_root/'aggregate.json')
    paired_contact_groups = {r['group']: r for r in read(paired_diagnosis_root/'contact_groups.json')}
    paired_diagnosis_note = (f"逐条件配对中，候选新增成功{paired_diagnosis['gained_success']}次、"
        f"失去成功{paired_diagnosis['lost_success']}次；新增实体接触"
        f"{paired_diagnosis['added_contacts']}次、消除接触{paired_diagnosis['removed_contacts']}次。"
        '汇总指标相近并不代表逐回合行为相同。'
        f"候选{paired_contact_groups['candidate']['geometric_contacts']}次接触中，"
        f"动态接触{paired_contact_groups['candidate']['dynamic_contacts']}次、"
        f"接触时已停车{paired_contact_groups['candidate']['contacts_while_stopped']}次；"
        '全部接触回合都曾进入无有效备用阶段，接触时未选中完整窗口可行分支。'
        '接触时零速只描述该时刻，不据此推断连续停车时长。详见'
        '`LOCAL_GOAL_THREE_SEED_FAILURE_DIAGNOSIS.md`。')
    candidate, plain, frozen = aggregate['candidate'], aggregate['plain'], all_stats['frozen_sac']
    candidate_label = dict(candidate, method='candidate_three_seeds')
    plain_label = dict(plain, method='plain_three_seeds')
    baseline_names = ['frozen_sac', 'nonlearning_reference', 'sac_backup_cbf',
        'sac_visible_cbf', 'sac_naive_occlusion', 'sac_no_safety', 'masked_v3b_selector']
    baseline_groups = [plain_label, *[all_stats[m] for m in baseline_names]]
    strongest_baseline = max(baseline_groups, key=lambda row: row['success_rate'])
    strongest_delta = candidate['success_rate'] - strongest_baseline['success_rate']
    strongest_label = ('普通匹配SAC（三种子）' if strongest_baseline['method'] == 'plain_three_seeds'
                      else LABELS.get(strongest_baseline['method'], strongest_baseline['method']))
    strongest_note = (f"预先声明的独立对照中，最高成功率点估计来自"
        f"{strongest_label}，"
        f"成功率{percent(strongest_baseline['success_rate'])}；候选三种子相差"
        f"{100*strongest_delta:+.2f}个百分点。普通SAC采用全部三种子的均值，未按测试挑选最佳种子。"
        '这是完整对照的描述性比较，不证明最高点估计方法在统计上优于所有方法。'
        '新增机制的训练预算归因仍使用候选与普通SAC的配对比较。')
    wall_original_path = ROOT/'wall/matched500k_20261108'
    wall_original = read(wall_original_path/'runtime.json')
    assert read(reserved/'completed.json')['all_surviving_affinities_restored']
    wall_path = reserved/'wall'
    wall = read(wall_path/'runtime.json')
    assert not wall['simulated_delay_trace_used']
    timing = {(r['method'],r['measurement']):r for r in wall['measurements']}
    wall_candidate = next(r for r in wall['outcomes'] if r['method'] == CANDIDATES[0])
    spans_root = ROOT/'wall/request_spans_reserved_20261108'
    assert read(spans_root/'completed.json')['all_surviving_affinities_restored']
    spans_path = spans_root/'wall/request_span_metrics.json'
    spans = read(spans_path)
    assert spans['all_launched_requests_accounted'] and spans['includes_boundary_waits']
    span_timing = {(r['method'],r['measurement']):r for r in spans['measurements']}
    sensor_span = span_timing[(CANDIDATES[0], 'sensor_to_validation_ms')]
    plant_span = span_timing[(CANDIDATES[0], 'sensor_to_effective_input_ready_ms')]
    span_note = (f"另外20个保留CPU核的实际墙钟回合增加逐请求时间戳。候选合法观测计算开始到结果重检查与派发决定，"
        f"P95/P99为{sensor_span['p95_ms']:.3f}/{sensor_span['p99_ms']:.3f}ms（{sensor_span['n']}个已检查请求）；"
        f"到对应来源输入首次作为物理区间有效控制返回为{plant_span['p95_ms']:.3f}/{plant_span['p99_ms']:.3f}ms"
        f"（{plant_span['n']}个实际应用请求）。完整跨度保留IPC、反馈、重检查与边界等待，"
        '不是纯计算，也没有测量真实硬件采样或驱动。接受、拒绝和尾部丢弃请求分别保留，'
        '不能把较快规划往返冒充完整链。详见`LOCAL_GOAL_RUNTIME_REQUEST_SPANS.md`。')
    branch_path = ROOT/'diagnosis/expanded_branch_snapshot_final_20261108/receipt.json'
    branch = read(branch_path)
    prediction_path = ROOT/'diagnosis/frozen_values_all_later_branches/receipt.json'
    prediction = read(prediction_path)
    full_prediction = prediction['results'][0]
    gradient_path = ROOT/'diagnosis/actor_replay_final_20261108/receipt.json'
    gradient = read(gradient_path)
    support_path = ROOT/'diagnosis/contact_supervision_20261108/receipt.json'
    support = read(support_path)
    assert support['original']['training']['heads']['physical_contact']['positives'] == 0
    repair_root = ROOT/'diagnosis/contact_support_repair_comparison'
    repair_receipt = read(repair_root/'receipt.json')
    repair = read(repair_root/'summary.json')
    assert repair_receipt['common_states'] == 151 and repair_receipt['key_episodes'] == 16
    assert not repair_receipt['independent_test_loaded']
    repair_auc = max(r['metrics']['physical_contact']['auc'] for r in repair[1:])
    repair_note = (f'补齐接触正例后的两种新价值模型在相同151个开发验证状态上，最高接触AUC为'
        f'{repair_auc:.5f}；四关键配置、两延迟闭环中每模型成功4/8、实体接触2/8、超时2/8。'
        '511仍超时、620仍接触，未显示关键失效修复。修订只涉及价值网络，'
        '没有新增Actor训练，也未替换当前冻结独立测试。详见 '
        '`LOCAL_GOAL_CONTACT_SUPERVISION_REPAIR.md`。')
    library_root = ROOT/'diagnosis/v4_recovery_constraint_analysis'
    library = read(library_root/'summary.json')
    assert library['states'] == 278 and library['sampled_best_effort_states'] == 28
    library_note = (f"两个开发布局的{library['states']}个合法快照实际检查"
        f"{library['candidate_trajectories']}条输入受限预测轨迹，原无备用的"
        f"{library['sampled_best_effort_states']}个抽样状态中恢复完整窗口可行性的数量为"
        f"{library['recovered_best_effort_states']}。停车后的动态占用与转向死路分别解释，"
        '有限库未找到解不等价于物理不可避免。详见`LOCAL_GOAL_RECOVERY_LIBRARY_DIAGNOSIS.md`。')
    consistency_root = ROOT/'evaluation/v4_single_macro_key'
    consistency = read(consistency_root/'paired_deployment.json')
    assert read(consistency_root/'receipt.json')['first_macro_physical_parity_verified']
    assert not consistency['independent_test_used'] and consistency['actor_training_steps'] == 0
    consistency_note = ('额外16个配对开发回合核对单次机动后回到冻结SAC与持续重选，'
        '各组前12个物理输入一致。两种修订价值模型均由重复组4/8成功变为单次组5/8，'
        '各组实体接触仍为2/8；620恢复通行，但511转为停车后动态接触，810005一组延迟失去成功。'
        '这说明调用方式能改变失效位置，单纯停止重复选择没有解决安全问题。'
        '它不否定准确参考策略Q在充分状态等条件下的策略改进性质，也未产生独立泛化结论。'
        '详见`LOCAL_GOAL_POLICY_CONTINUATION_DIAGNOSIS.md`。')
    assert all(g['repeated_success']==4 and g['single_success']==5 and
        g['repeated_geometric_contact']==g['single_geometric_contact']==2 for g in consistency['groups'])
    alias_context_root = ROOT/'diagnosis/feature_aliasing_v2_20261108/context_audit'
    alias_context = read(alias_context_root/'summary.json')
    assert alias_context['initial_state_groups'] == alias_context['groups'] == 76
    assert alias_context['both_factors_differ_groups'] == 76
    alias_note = ('76组同输入配对全部来自初始时刻，目标动态seed与延迟profile同时变化。'
        '其中48个完整标签组的V3与适配编码器V4全部选择同一candidate8，'
        '26/48相对零残差22/48可由该子集固定机动偏置复现，不能作为状态条件化恢复能力证据。'
        '该结论不推广为整个模型恒选同一动作。详见`LOCAL_GOAL_FEATURE_ALIASING_DIAGNOSIS.md`。')
    factorial_root = ROOT/'diagnosis/factorial_futures_20261108'
    factorial_analysis = factorial_root/'analysis'
    factorial_receipt = read(factorial_analysis/'receipt.json')
    assert factorial_receipt['complete'] and factorial_receipt['snapshots'] == 4
    assert factorial_receipt['branches'] == 96 and not factorial_receipt['independent_test_used']
    factors = {r['factor']:r for r in read(factorial_analysis/'factor_summary.json')}
    factorial_contacts = read(factorial_analysis/'contacts/summary.json')
    assert factorial_contacts['geometric_contacts'] == factorial_contacts['dynamic_contacts']
    assert factorial_contacts['geometric_contacts'] == factorial_contacts['contacts_with_zero_terminal_speed']
    rf, df = factors['target_future'], factors['delay_future']
    factorial_note = (f"在511、620开发案例的4个中途快照实际完成96条2×2未来因子分支，"
        '固定完整过去、当前隐藏状态和承诺队列，只分别改变未来目标随机数流和未来新请求服务时间。'
        f"目标因素的{rf['pairs']}个动作配对中，{rf['pairs_with_target_path_divergence']}对实际目标轨迹分叉，"
        f"{rf['pairs_with_success_change']}对成功后果改变；新请求延迟因素的{df['pairs']}对中，"
        f"{df['pairs_with_control_divergence']}对控制改变、{df['pairs_with_success_change']}对成功后果改变。"
        f"本批{factorial_contacts['geometric_contacts']}次几何接触均来自动态目标接近已停车车辆，"
        f"碰撞区间前的严格停车时间下界为"
        f"{factorial_contacts['minimum_stationary_before_contact_lower_s']:.1f}–"
        f"{factorial_contacts['maximum_stationary_before_contact_lower_s']:.1f}s；"
        '部分共同未接触机动仍超时，不能将停车当作任务接续。'
        '配对嵌套在4个快照内，不当作独立总体样本；有限候选交集不作为持续安全集。'
        '详见`LOCAL_GOAL_FUTURE_FACTOR_DIAGNOSIS.md`。')
    decomposition_root = ROOT/'diagnosis/request_runtime_decomposition_20261108'
    decomposition = {r['component']:r for r in read(decomposition_root/'summary.json')
                     if r['method'] == CANDIDATES[0]}
    decomposition_note = (f"候选{decomposition['total_ms']['requests']}条已检查请求的平均完整跨度"
        f"{decomposition['total_ms']['mean_ms']:.3f}ms，其中worker执行"
        f"{decomposition['worker_execution']['mean_ms']:.3f}ms，返回等待及IPC为"
        f"{decomposition['response_wait_and_ipc']['mean_ms']:.3f}ms。"
        '六段逐请求求和与原跨度一致；各段分位数不能相加。100ms周期的接收与验证调度'
        '意味着只增加GPU算力或缩短网络计算不保证完整跨度同步下降，原时延目标仍按完整测量判定。')
    request_replay_path = ROOT/'diagnosis/request_interface_parity_20261108/receipt.json'
    request_replay = read(request_replay_path)
    replay_frames = sum(r['frames'] for r in request_replay['methods'])
    replay_difference = max(r['max_abs_request_difference'] for r in request_replay['methods'])
    assert request_replay['parameters_updated'] == request_replay['physical_plant_steps'] == 0
    assert not request_replay['independent_test_loaded']
    failure = read(contacts/'summary.json')
    key_path = ROOT/'analysis/masked_actor500k_key_cases/metrics.json'
    key = read(key_path)
    external_paths = [ROOT/'external'/name/'completed.json' for name in
                      ['native_transfer_initial100','native_transfer_candidate100']]
    external = [read(p) for p in external_paths]
    assert all(d['complete_grid'] and not d['original_stage3e_executor'] for d in external)
    training_path = ROOT/'training/final_weight_verification_20261108.json'
    training = read(training_path)['models']
    assert len(training) == 6 and all(r['physical_steps'] == 500000 and
        r['updates'] == 497952 and r['finite_weights'] and
        r['policy_bytes_same_as_final_checkpoint'] for r in training)
    trained_steps = sum(r['physical_steps'] for r in training)
    trained_updates = sum(r['updates'] for r in training)
    delta = intervals['success']['estimate']
    lower, upper = intervals['success']['crossed_bootstrap_95']
    no_backup_change = candidate['no_backup_step_rate']/frozen['no_backup_step_rate']-1
    no_backup_per_episode = ((candidate['no_valid_backup_steps']/candidate['episodes'])/
        (frozen['no_valid_backup_steps']/frozen['episodes'])-1)
    chain = timing[(CANDIDATES[0], 'roundtrip_ms')]
    compute = timing[(CANDIDATES[0], 'compute_ms')]
    complete_chain = timing[(CANDIDATES[0], 'complete_chain_ms')]

    FINAL.mkdir(parents=True, exist_ok=True)
    figure_sources = [
        (ROOT/'analysis/masked_actor500k_key_cases', 'key_cases'),
        (ROOT/'figures/all_seed_development', 'development'),
        (ROOT/'figures/independent_all_seeds', 'independent_seeds'),
        (ROOT/'figures/independent_all_methods', 'independent_methods'),
        (ROOT/'analysis/v4_repair_key_cases', 'supervision_repair'),
        (library_root, 'recovery_constraints'),
        (ROOT/'figures/reserved_runtime_v2', 'runtime_reserved'),
        (ROOT/'figures/request_spans_v2', 'runtime_requests'),
        (ROOT/'figures/factorial_futures_v2_20261108', 'future_factors')]
    figure_manifest = []
    for origin, destination in figure_sources:
        target = FIGURES/destination
        target.mkdir(parents=True, exist_ok=True)
        for source in sorted(origin.iterdir()):
            if source.is_file() and (source.suffix in ['.png','.pdf','.svg'] or
                                    source.name in ['receipt.json','metrics.csv','metrics.json','REPORT.md',
                                                    'matched_three_seed_receipt.json']):
                output = target/source.name
                shutil.copy2(source, output)
                figure_manifest.append(dict(source=source.as_posix(), file=output.as_posix(), sha256=sha(output)))
    save(FINAL/'figure_manifest.json', figure_manifest)
    acceptance = []

    def criterion(name, target, observed, passed, evidence, status=None):
        acceptance.append(dict(metric=name, target=target, observed=observed,
            status=status or ('PASS' if passed else 'UNMET'), evidence=evidence))

    criterion('success_rate', '>=85%', percent(candidate['success_rate']),
        candidate['success_rate'] >= .85, (seeds/'aggregate.json').as_posix())
    criterion('baseline_gain', '>=5 percentage points over the strongest declared independent baseline',
        f"{100*strongest_delta:+.3f} percentage points relative to {strongest_baseline['method']}; "
        f"matched three-seed SAC comparison separately {100*delta:+.3f} percentage points",
        strongest_delta >= .05, (FINAL/'strongest_baseline.json').as_posix())
    criterion('contact_rate', '<=0.5%', percent(candidate['contact_rate']),
        candidate['contact_rate'] <= .005, (seeds/'aggregate.json').as_posix())
    criterion('certified_contact', 'zero contact inside a nonempty certified execution domain',
        '0 dynamically certified steps; vacuous zero is not a pass', False,
        'research/LOCAL_GOAL_TERMINAL_DOMAIN_ANALYSIS.md', 'NOT_DEMONSTRATED')
    criterion('timeout_rate', '<=10%', percent(candidate['timeout_rate']),
        candidate['timeout_rate'] <= .1, (seeds/'aggregate.json').as_posix())
    criterion('no_valid_recovery', '>=25% reduction relative to frozen SAC',
        f'per physical step {signed(no_backup_change)}; per episode {signed(no_backup_per_episode)}; '
        'primary denominator was not preregistered', False,
        (independent/'summary.json').as_posix(), 'NOT_PREDEFINED')
    criterion('recovery_task_completion', '>=10 percentage points on a fixed challenge set',
        'no separate preregistered challenge-set denominator', False, key_path.as_posix(), 'NOT_PREDEFINED')
    criterion('recovery_prediction_auc', '>=0.90 with closed-loop decision benefit',
        f"contact AUC={full_prediction['auc']['physical_contact']:.5f}, "
        f"AUPRC={full_prediction['auprc']['physical_contact']:.5f}; later development branches", False,
        prediction_path.as_posix())
    criterion('difficult_state_recall', '>=95% on predefined difficult states',
        'no fixed difficult-state acceptance definition; contact recall at 0.5 is '
        f"{percent(full_prediction['classification']['physical_contact']['recall'])}", False,
        prediction_path.as_posix(), 'NOT_PREDEFINED')
    for metric, field, limit, target in [
        ('intervention_energy','accepted_reference_intervention_energy_relative_change',-.2,'>=20% decrease'),
        ('control_tv','tv_per_m_relative_change',.05,'<=5% increase'),
        ('travel_time','sim_s_relative_change',.05,'<=5% increase')]:
        value = common[field]
        criterion(metric, target, signed(value)+f" on {common['paired_success_episodes']} paired successes",
            value is not None and value <= limit, (seeds/'common_success.json').as_posix())
    criterion('safety_chain_p95', '<=80ms complete safety execution chain',
        f"sensor computation to validation/dispatch {sensor_span['p95_ms']:.3f}ms, including boundary waits; "
        f"planner roundtrip separately {chain['p95_ms']:.3f}ms", False,
        spans_path.as_posix(), 'UNMET' if sensor_span['p95_ms'] > 80 else 'NOT_DEMONSTRATED')
    criterion('safety_chain_p99', '<=100ms complete safety execution chain',
        f"sensor computation to validation/dispatch {sensor_span['p99_ms']:.3f}ms, including boundary waits; "
        f"planner roundtrip separately {chain['p99_ms']:.3f}ms", False,
        spans_path.as_posix(), 'UNMET' if sensor_span['p99_ms'] > 100 else 'NOT_DEMONSTRATED')
    criterion('deadline_miss', '<=1%', percent(wall_candidate['executor_deadline_miss_rate']),
        wall_candidate['executor_deadline_miss_rate'] <= .01, (wall_path/'runtime.json').as_posix())
    criterion('dynamic_certificate_coverage', '>=60% in declared operating domain', '0%', False,
        'research/LOCAL_GOAL_TERMINAL_DOMAIN_ANALYSIS.md')
    criterion('unseen_layouts', '>=200', 200, True, (independent/'receipt.json').as_posix())
    criterion('independent_dynamic_instances', '>=600 distinct dynamic instances, clustered in 200 layouts',
        '600 target-present instances + 200 absent pairs', True, (ROOT/'independent_freeze_v2.json').as_posix())
    criterion('external_simulation', '>=100 valid evaluation episodes',
        'candidate 100 native episodes, 0 success, 100 out of road', True,
        external_paths[-1].as_posix())
    criterion('external_full_system', 'complete Stage3E system transferred to MetaDrive',
        'native bridge lacks original Stage3E graph-occupancy executor', False,
        external_paths[-1].as_posix(), 'PARTIAL')
    strongest_has_three_seeds = strongest_baseline['method'] == 'plain_three_seeds'
    criterion('training_seeds', 'candidate and strongest baseline each 3 training seeds',
        f"candidate 3 and matched plain SAC 3 completed final 500k models; "
        f"highest-point independent baseline is {strongest_baseline['method']}; "
        'fixed-policy execution layers and the nonlearning planner have no additional training repeats',
        strongest_has_three_seeds, training_path.as_posix(),
        'PASS' if strongest_has_three_seeds else 'NOT_DEMONSTRATED')
    save(FINAL/'acceptance.json', acceptance)
    save(FINAL/'strongest_baseline.json', dict(baseline_groups=[dict(
        method=r['method'], episodes=r['episodes'], success=r['success'], success_rate=r['success_rate'])
        for r in baseline_groups], highest_success_point_estimate=strongest_baseline['method'],
        candidate_success_rate=candidate['success_rate'],
        candidate_delta_over_highest_point_estimate=strongest_delta,
        matched_sac_success_delta=delta, test_used_for_policy_selection=False,
        scope='descriptive maximum over predeclared methods; no best-seed or checkpoint selection'))
    csv_write(FINAL/'acceptance.csv', acceptance)
    csv_write(FINAL/'independent_summary.csv', [all_stats[m] for m in sorted(all_stats)])
    csv_write(FINAL/'three_seed_summary.csv', [candidate_label, plain_label])
    csv_write(FINAL/'development_summary.csv', [dev_stats[m] for m in sorted(dev_stats)])

    headline = (f"候选三种子成功率{percent(candidate['success_rate'])}，普通匹配SAC为"
        f"{percent(plain['success_rate'])}；差值{100*delta:+.2f}个百分点，"
        f"地图与训练种子交叉重采样95%区间[{100*lower:.2f}, {100*upper:.2f}]个百分点。"
        f"候选实体接触率{percent(candidate['contact_rate'])}、超时率{percent(candidate['timeout_rate'])}。")
    independent_scope = ('测试固定为200张未见多边形地图，每图3个目标存在动态实例与1个空目标配对，'
        '各使用两组共同延迟。每方法1600回合；三种子每组4800回合仍只有200个地图簇。'
        '全部检查点预先指定为最终500k，不依据测试选择种子、阈值或模型。')
    source_scope = (f'原始记录：`{ROOT.as_posix()}`。完整独立比较索引：'
        f'`{independent.as_posix()}`；三种子配对：`{seeds.as_posix()}`。')
    reports = []
    reports.append(write_report('FINAL_EXPERIMENT_REPORT.md', [
        '# 本地GPU研究实验结果', '', headline, '', independent_scope, '',
        '## 实际完成的训练和数据', '',
        f'六个正式训练全部完成，共{trained_steps:,}物理步、{trained_updates:,}次参数更新。'
        '主方法和普通残差SAC均为194501/194502/194503三个种子，每个500000步。'
        '网络更新与推理使用本地RTX 4080 SUPER；CPU执行场景交互与安全计算，未连接服务器。', '',
        f'六个种子的原始Critic损失、KL与熵系数曲线见 `{FIGURES.as_posix()}/training/`。'
        '曲线使用逐次保存的优化器统计，不做平滑，也不当成评价成功率曲线。'
        '所有种子的熵系数在最后约495k日志点降至约6e-13，说明这一现象是两组共同优化特征；'
        '尚不能由它单独归因候选退化。', '',
        f"长后续分支快照为{branch['states']}状态、{branch['branches']}分支、{branch['map_groups']}地图；"
        f"{branch['known_contact_labels']}条实体接触标签已知，其中{branch['contact_positives']}正例；"
        f"{branch['unknown_contact_labels']}条保持mask。主模型固定使用其中较早的419状态/4609分支清单，"
        '321训练状态/63地图、45可比验证状态/4地图；其余53个旧机动库留出状态不加入训练。'
        '此前Stage4B的20000状态/120000短分支另存历史，不能与本轮完整后续状态相加冒充新数据规模。', '',
        '后续复核发现，冻结V3接触头的539条已知训练标签全部为负例，验证正例仅3条。'
        '原训练前置检查没有检查各头类别支持；这里如实报告该候选的冻结性能，不能将弱接触预测'
        '当成充分正例监督后的能力上限。已有独立价值模型修订开发实验，见 '
        '`LOCAL_GOAL_CONTACT_SUPERVISION_DIAGNOSIS.md` 与 `LOCAL_GOAL_CONTACT_SUPERVISION_REPAIR.md`；'
        '修订模型未替换本报告的冻结测试权重。', '',
        repair_note, '', library_note, '', consistency_note, '', alias_note, '', factorial_note, '',
        '精确输入等价、同观测多未来的共同候选与冻结模型选择，见 '
        '`LOCAL_GOAL_FEATURE_ALIASING_DIAGNOSIS.md`。该开发表诊断没有修改当前独立测试。', '',
        '## 完整独立结果', '', table([frozen, *[all_stats[m] for m in BASELINES+CANDIDATES],
            all_stats['masked_v3b_selector']]), '',
        '三种子总体统计与置信区间见 `FINAL_BASELINE_COMPARISON.md`。实体接触来自稠密几何审计；'
        '保守停止、风险、无备用和超时分别保留，列之间不强行当作互斥事件。', '',
        '## 四个关键开发案例', '',
        '| 配置 | 方法 | 延迟 | 成功 | 接触 | 结束s | 首次显露s | 首次停车s | 实际输入首分歧s |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
        *[f"| {r['case_id']} | {r['method']} | {r['profile']} | {int(r['success'])} | "
          f"{int(r['geometric_contact'])} | {r['sim_s']:.1f} | {r['first_detection_s']} | "
          f"{r['first_rest_s']} | {r['first_physical_difference_s']} |" for r in key], '',
        '511候选转为无实体接触的保守停止，仍未完成任务。620候选两延迟均在18.7s前后接触且仍在运动，'
        '其余三种方法成功；名义请求从0s不同，实际输入直到7.5s才分歧。810005候选与普通SAC均成功，'
        '不能归为候选独有增益。810011四种方法均成功。', '',
        '轨迹保留显露、停车、约束和实际输入边界，图与32条事件指标位于 '
        f'`{ROOT.as_posix()}/analysis/masked_actor500k_key_cases/`。', '', source_scope]))

    reports.append(write_report('FINAL_BASELINE_COMPARISON.md', [
        '# 统一Baseline与三种子比较', '', headline, '', independent_scope, '',
        strongest_note, '',
        '| 训练组 | 种子 | 回合 | 成功 | 接触 | 超时 |', '|---|---:|---:|---:|---:|---:|',
        *[f"| {r['group']} | {r['seed']} | {r['episodes']} | {r['success']} | {r['geometric_contact']} | {r['timeout']} |"
          for r in read(seeds/'per_seed.json')], '',
        f"候选/普通成功率的种子间标准差分别为{100*candidate['seed_success_rate_sd']:.2f}/"
        f"{100*plain['seed_success_rate_sd']:.2f}个百分点。只有三个训练种子，种子泛化区间仍不精确。", '',
        paired_diagnosis_note, '',
        f"三种子聚合图：`{FIGURES.as_posix()}/independent_seeds/matched_three_seed.pdf`；"
        '原始种子点和地图/训练种子交叉重采样区间均保留。', '',
        '## 相同基础策略的执行层对照', '',
        table([all_stats[m] for m in ['frozen_sac','nonlearning_reference','sac_backup_cbf',
            'sac_visible_cbf','sac_naive_occlusion','sac_no_safety']]), '',
        '这些基线复用同一冻结基础SAC；移除/替换执行层没有在各层重新充分训练策略，属于执行层消融。'
        'Backup CBF是项目内适配，不能代替原论文完整复现。无安全层的无备用指标不适用。', '',
        '## 历史学习方法与预算', '',
        table([dev_stats[m] for m in ['frozen_sac','plain_residual_500k','masked_outcome_residual_500k',
            'intervention_only_sac_historical200k','recovery_guided_sac_historical200k']]), '',
        '历史仅干预成本与旧恢复引导均为200k直接策略；本轮匹配组是500k残差策略，初始化、动作结构及'
        '训练预算不同。历史统一开发回归有比较价值，但不能将差异完全归于新增价值模型。'
        '历史/重复113配置只用于开发，不能与独立200布局合并为泛化样本。', '',
        f"共同成功{common['paired_success_episodes']}对中，候选相对普通SAC通行时间"
        f"{signed(common['sim_s_relative_change'])}、单位距离TV{signed(common['tv_per_m_relative_change'])}、"
        f"全区间参照干预能量{signed(common['accepted_reference_intervention_energy_relative_change'])}。"
        '这是成功条件下的配对描述，不能掩盖失败率。干预参照为最近已接受请求，可能陈旧。', '', source_scope]))

    ablation_names = ['masked_v3b_selector','masked_v3b_noqueue_selector',
                      'masked_v3b_notask_selector','training_best_constant_maneuver']
    ablation_lines = ['# 恢复价值模块消融', '',
        '消融使用同一主数据清单、分组、训练预算和共同任务效用，作用于冻结Actor的机动排序器。'
        '完整Actor仅有匹配普通SAC对照，没有把排序模块消融冒充完整Actor训练因果消融。', '',
        table([dev_stats[m] for m in ablation_names]), '']
    for name in ablation_names[1:]:
        result = ablation_paired[f'{name}__vs__masked_v3b_selector']
        ablation_lines.append(f"- {name}相对完整排序器：成功差{100*result['success_delta']:+.2f}个百分点；"
            f"地图聚类95%区间[{100*result['success_delta_cluster_bootstrap_95'][0]:.2f}, "
            f"{100*result['success_delta_cluster_bootstrap_95'][1]:.2f}]。")
    ablation_lines += ['', '## 后采集分支', '',
        '| 模型 | 新地图状态 | 排序遗憾 | 相对原动作成功标签差 | 已知接触标签差 | 接触AUC | AUPRC |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for result in prediction['results']:
        subset = result['subsets']['new_map_groups']
        ablation_lines.append(f"| {Path(result['model']).parent.name} | {subset['states']} | "
            f"{subset['selected_regret']:.5f} | {subset['selected_success_delta']:+d} | "
            f"{subset['selected_known_contact_delta']:+d} | {result['auc']['physical_contact']:.5f} | "
            f"{result['auprc']['physical_contact']:.5f} |")
    ablation_lines += ['',
        '新地图比较包含45地图、522状态；分类统计使用全部新增543状态/49地图。原动作遗憾0.13351，'
        '训练折预选固定机动为0.11972。完整模型改善局部排序，但去队列相当或更好，仍不支持稳定独有队列收益。'
        '534/5621已知分支为接触，正例占比9.50%，AUPRC需结合这一基数解释。', '',
        f"训练后固定Critic在4096个保存Replay转移上，加权辅助梯度/Q梯度中位数"
        f"{gradient['auxiliary_to_q_gradient']['p50']:.5f}，P95 "
        f"{gradient['auxiliary_to_q_gradient']['p95']:.5f}，方向余弦均值"
        f"{gradient['mean_gradient_cosine']:.5f}。它是训练后分析，不是训练时梯度。"
        '预测质量弱与优化信号弱均存在，不能靠单一权重增大解决。'
        '其中原接触头训练标签只有539个负例、没有正例，这是已确认的监督覆盖缺口；'
        '修订价值模型另作开发实验，不改变上述冻结比较。', '',
        repair_note, '', library_note, '', consistency_note, '',
        f"预测/梯度图：`{FIGURES.as_posix()}/mechanism/`。数据：`{prediction_path.parent.as_posix()}`。"]
    reports.append(write_report('FINAL_ABLATION_REPORT.md', ablation_lines))

    reports.append(write_report('FINAL_GENERALIZATION_REPORT.md', [
        '# 独立泛化与外部迁移', '', headline, '', independent_scope, '',
        '## 目标存在与空目标配对', '',
        '| 方法 | 目标 | 回合 | 成功 | 接触 | 超时 |', '|---|---|---:|---:|---:|---:|',
        *[f"| {r['method']} | {r['target']} | {r['episodes']} | {r['success']} | "
          f"{r['geometric_contact']} | {r['timeout']} |" for r in stats
          if r['method'] in ['frozen_sac', BASELINES[0], CANDIDATES[0], 'masked_v3b_selector']
          and r['profile'] == 'all' and r['target'] != 'all'], '',
        '动态实例、目标有/无配对与延迟脚本嵌套在地图内；不把这些重复当成独立布局。'
        '三种子全部采用最终500k。以后若依据本次测试诊断更改方法，需重新冻结未查看的布局进行泛化评估。', '',
        '## MetaDrive原生闭环', '',
        '| 方法 | 回合 | 成功 | 原生接触事件 | 驶出道路 | 超时 |', '|---|---:|---:|---:|---:|---:|',
        *[f"| {name} | {row['episodes']} | {row['success']} | {row['geometric_contact']} | "
          f"{row['out_of_road']} | {row['timeout']} |" for result in external for name,row in result['methods'].items()], '',
        '四种策略共400个实际原生物理回合，候选100回合全部驶出道路。零接触不能解释为外部安全成功。'
        '原生规划器18次到达表明任务可完成，但零样本传感/动作桥和道路跟踪仍不充分。'
        '缺少原Stage3E完整图占用执行层，这组结果是迁移失败诊断，完整方法外部验收未通过。'
        '原生接触、驶出道路、超时可能重叠，沿用原生定义。', '',
        '## 真实实验接口', '',
        '沿用 `research/REAL_EXPERIMENT_DATA_INTERFACE.md` 与 `src/stage2b/replay.py`。'
        '接口含时间戳、定位/里程计、LiDAR/可见轨迹、合法占用、请求/应用队列、执行反馈、'
        '八头价值与机动来源；既有五帧仿真示例是可运行接口示例，未收到实机数据。'
        '离线回放能核对给定观测下的控制、风险与耗时，新策略的真实闭环效果由客户硬件实验验证。', '',
        f'新增`python -m src.local_goal.infer`加载冻结权重，消费合法96维特征并保留12tick机动保持。'
        f'五种策略的{replay_frames}个已有开发请求以CPU逐条复现，最大绝对差{replay_difference:.3g}；'
        '输出为归一化速度/曲率请求，仍需Stage3E执行过滤。该入口不从原始LiDAR生成完整观测，'
        '也不推进真实或仿真车辆。示例为`data/local_goal_dispatch_example.npz`。', '',
        source_scope]))

    safety_lines = ['# 实际时延与安全失效', '',
        f"候选工作进程计算P95/P99={compute['p95_ms']:.3f}/{compute['p99_ms']:.3f}ms；"
        f"含IPC和调度往返={chain['p95_ms']:.3f}/{chain['p99_ms']:.3f}ms；"
        f"含等待完整请求链={complete_chain['p95_ms']:.3f}/{complete_chain['p99_ms']:.3f}ms。"
        f"截止失败{wall_candidate['executor_deadline_misses']}/{wall_candidate['physical_steps']}="
        f"{percent(wall_candidate['executor_deadline_miss_rate'])}。这组为保留0–3逻辑核后的实测；"
        '规划往返不包含全部传感、反馈及接收后重检查，完整请求链代理含接收与边界等待。'
        '两者均不冒充单独测量的完整安全执行链。', '',
        '| 方法 | 墙钟回合 | 成功 | 接触 | 超时 | 截止失败/物理步 |', '|---|---:|---:|---:|---:|---:|',
        *[f"| {r['method']} | {r['episodes']} | {r['success']} | {r['geometric_contact']} | "
          f"{r['timeout']} | {r['executor_deadline_misses']}/{r['physical_steps']} |" for r in wall['outcomes']], '',
        '各方法5回合，顺序固定；进程内静态缓存复用使首方法几何准备较慢，不能归为其他方法效率提升。'
        '原并行负载20回合完整保留；新增保留逻辑核20回合使用同一五配置、四策略及固定顺序，'
        '本项目批量评估暂时避开0–3逻辑核，结束后恢复原亲和性。GPU仍与本项目评估共享。'
        '两组墙钟行为各受实际调度影响；策略效果归因使用共同延迟网格。'
        '保留动态覆盖、区间几何、变化率限制、过期拒绝及反馈备用；没有用缩短预测窗口换速度。', '',
        '## 两种资源条件下的候选计时', '',
        '| 条件 | 测量 | n | P95ms | P99ms |', '|---|---|---:|---:|---:|',
        *[f"| {condition} | {r['measurement']} | {r['n']} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} |"
          for condition, record in [('并行评估原配置', wall_original), ('保留逻辑核0–3', wall)]
          for r in record['measurements'] if r['method']==CANDIDATES[0]
          and r['measurement'] in ['compute_ms', 'roundtrip_ms', 'complete_chain_ms']], '',
        span_note, '', decomposition_note, '',
        '## 完整独立接触诊断', '',
        '| 方法 | 回合 | 接触 | 动态 | 静态/边界 | 接触时静止 | 最后完整窗口通过 |',
        '|---|---:|---:|---:|---:|---:|---:|',
        *[f"| {r['method']} | {r['episodes']} | {r['geometric_contacts']} | {r['dynamic_contacts']} | "
          f"{r['static_or_world_contacts']} | {r['contacts_while_stopped']} | {r['contacted_episodes_final_finite']} |"
          for r in failure], '',
        '接触时停车不等于动态安全。诊断按已保存实体轨迹、稠密静态分离轴和动态矩形圆间隙复核；'
        '不将“当前七分支库无备用”推断为物理上不可避免。隐藏目标真值仅在离线几何诊断使用。', '',
        f"候选每物理步无备用相对冻结SAC变化{signed(no_backup_change)}，每回合变化"
        f"{signed(no_backup_per_episode)}。原目标未预先固定主分母，两种暴露同时报告，不事后选择较好分母。", '',
        '## 持续认证', '',
        '原有可见/朴素CBF基线包含OSQP约束，主执行器是延迟感知的有限时域检查与反馈备用。'
        '0.8s前缀、4.6s完整窗口、下一窗口可连接和动态持续认证分别记录。'
        '动态持续认证覆盖为0；认证内0接触是空覆盖，不能报告安全通过。'
        '30个合法快照的覆盖上界排除了现有静止终端充分判据，不排除其他运动反馈不变集。', '',
        library_note, '',
        f'细分计时：`{wall_path.as_posix()}/runtime.json`；原条件：`{wall_original_path.as_posix()}/runtime.json`；'
        f'接触事件：`{contacts.as_posix()}/contact_events.csv`。']
    reports.append(write_report('FINAL_RUNTIME_AND_SAFETY_REPORT.md', safety_lines))

    acceptance_table = ['| 指标 | 目标 | 实测 | 判断 |', '|---|---|---|---|']
    acceptance_table += [f"| {r['metric']} | {r['target']} | {r['observed']} | {r['status']} |" for r in acceptance]
    reports.append(write_report('FINAL_DELIVERY_REPORT.md', [
        '# 本地研究交付与验收差距', '',
        '本次冻结迭代的实现、六个正式GPU训练和全部冻结评估已经完成；当前候选未达到联合科学目标，'
        '没有形成有证据支持的独有队列条件化性能贡献。源码、配置、权重与结果对应保存，研究目标继续保留为未达成。', '',
        headline, '', paired_diagnosis_note, '',
        strongest_note, '',
        f'实际正式训练{trained_steps:,}物理步、{trained_updates:,}次参数更新；'
        f"独立完整网格{receipt['episodes']:,}回合、13种方法/种子，每种1600回合；"
        f"外部MetaDrive{sum(r['episodes'] for r in external)}回合，两个资源条件40个墙钟回合，"
        '另有20个保留核的逐请求计时回合；入口验证另存且不计入。', '',
        '## 验收对照', '', *acceptance_table, '',
        '## 交付入口', '',
        '- `research/FINAL_METHOD.md`：数学定义、八头模型、Actor损失、SMDP及安全语义。',
        '- `research/FINAL_EXPERIMENT_REPORT.md`：训练规模、独立结果及四关键轨迹。',
        '- `research/FINAL_BASELINE_COMPARISON.md`：三种子、执行层和历史200k对照。',
        '- `research/FINAL_ABLATION_REPORT.md`：队列、任务头、固定机动及梯度诊断。',
        '- `research/FINAL_GENERALIZATION_REPORT.md`：200布局配对、外部失败与实机接口。',
        '- `research/FINAL_RUNTIME_AND_SAFETY_REPORT.md`：真实链耗时、接触根因及终端缺口。',
        '- `models/final/local_goal_20261108/manifest.json`：与来源一致的六模型、基础SAC及三种价值权重。',
        '- `research/LOCAL_GOAL_REPRODUCTION.md`：数据定义、冻结训练、闭环评价和请求回放命令。',
        f'- `{FINAL.as_posix()}`：汇总CSV、验收JSON/CSV与来源receipt。',
        f'- `{ROOT.as_posix()}`：完整检查点、优化器、Replay、物理账本、逐配置轨迹和全部失败。', '',
        '## 方法判断与后续优先级', '',
        '恢复/安全Critic、动作条件化风险、延迟动作历史和任务恢复规划均有相关先例，'
        '本轮提出的具体组合需要稳定闭环增益及消融支撑，当前证据尚未满足。'
        '历史Stage4B原报告与文献缓存保留，新结果以这组本地报告为准。', '',
        '现有价值模型风险辨识接近随机、Actor辅助信号弱，执行器又允许失去备用后继续尽力控制。'
        '后续优先在训练/开发域研究进入危险区域前可维持的反馈恢复集合，连同合法信息下的多未来风险表示，'
        '先验证恢复集合非空及任务可续接，再投入新Actor训练。'
        '不能通过增加停车、扩大旧奖励权重、复用已查看测试挑模型或改变目标运动假设达标。'
        '完整Stage3E外部桥接是另一个必要缺口。', '', repair_note, '', library_note, '', consistency_note, '',
        alias_note, '', factorial_note, '', span_note, '', decomposition_note, '', source_scope]))
    sources = [independent/'receipt.json', independent/'summary.json', independent/'paired.json',
        development/'receipt.json', seeds/'receipt.json', seeds/'aggregate.json', seeds/'crossed_intervals.json',
        seeds/'common_success.json', contacts/'receipt.json', branch_path, prediction_path, gradient_path,
        key_path, training_path, wall_path/'runtime.json', ablation_pair_path, support_path,
        repair_root/'receipt.json', repair_root/'summary.json', repair_root/'key_summary.csv',
        Path('research/LOCAL_GOAL_CONTACT_SUPERVISION_REPAIR.md'), library_root/'receipt.json',
        library_root/'summary.json', library_root/'provenance_amendment.json',
        Path('research/LOCAL_GOAL_RECOVERY_LIBRARY_DIAGNOSIS.md'),
        spans_path, spans_root/'resource_isolation.json',
        Path('research/LOCAL_GOAL_RUNTIME_REQUEST_SPANS.md'),
        consistency_root/'receipt.json',consistency_root/'paired_deployment.json',
        ROOT/'diagnosis/v4_single_macro_contacts/receipt.json',
        Path('research/LOCAL_GOAL_POLICY_CONTINUATION_DIAGNOSIS.md'),
        wall_original_path/'runtime.json', reserved/'resource_isolation.json', *external_paths,
        Path('research/FINAL_METHOD.md'), Path('research/STAGE4B_NOVELTY_ASSESSMENT.md'),
        request_replay_path, Path('src/local_goal/infer.py'),
        Path('data/local_goal_dispatch_example.json'),
        Path('research/REAL_EXPERIMENT_DATA_INTERFACE.md'),
        Path('research/LOCAL_GOAL_REPRODUCTION.md'),
        FIGURES/'training/receipt.json',
        FINAL/'strongest_baseline.json',
        ROOT/'diagnosis/feature_aliasing_v2_20261108/receipt.json',
        ROOT/'diagnosis/feature_aliasing_v2_20261108/shared_action_summary.json',
        ROOT/'diagnosis/feature_aliasing_v2_20261108/model_scores/receipt.json',
        alias_context_root/'receipt.json', alias_context_root/'summary.json',
        alias_context_root/'later_development_context.json',
        factorial_root/'receipt.json', factorial_root/'observed_dependency_hashes.json',
        factorial_analysis/'receipt.json', factorial_analysis/'factor_summary.json',
        factorial_analysis/'model_scores.json',
        factorial_analysis/'contacts/receipt.json', factorial_analysis/'contacts/summary.json',
        Path('research/LOCAL_GOAL_FUTURE_FACTOR_DIAGNOSIS.md'),
        decomposition_root/'receipt.json', decomposition_root/'summary.json',
        Path('research/LOCAL_GOAL_FEATURE_ALIASING_DIAGNOSIS.md'),
        paired_diagnosis_root/'receipt.json', paired_diagnosis_root/'aggregate.json',
        paired_diagnosis_root/'contact_groups.json',
        paired_diagnosis_root/'paired_outcomes.csv', paired_diagnosis_root/'transition_counts.csv',
        ROOT/'figures/independent_all_seeds/matched_three_seed_receipt.json',
        Path('research/LOCAL_GOAL_THREE_SEED_FAILURE_DIAGNOSIS.md'),
        Path('configs/GOAL_LOCAL_TASK.json'), Path('models/final/local_goal_20261108/manifest.json')]
    save(FINAL/'receipt.json', dict(created_at=datetime.now(timezone.utc).isoformat(),
        complete_declared_grids=True, independent_episodes=20800, independent_layouts=200,
        independent_target_present_instances=600, training_physical_steps=trained_steps,
        training_updates=trained_updates, local_gpu_only=True, remote_connections_this_goal=0,
        scientific_goal_achieved=False, goal_marked_complete=False,
        sources={p.as_posix():sha(p) for p in sources}, reports={p.as_posix():sha(p) for p in reports},
        acceptance_sha256=sha(FINAL/'acceptance.json'), independent_test_model_selection=False,
        figure_manifest_sha256=sha(FINAL/'figure_manifest.json')))
    status = read('research/PROJECT_STATUS.json')
    status.update(final_report=reports[-1].as_posix(), scientific_goal_achieved=False,
        current_iteration='complete_frozen_comparison_targets_unmet', status='in_progress',
        acceptance_summary=dict(passed=sum(r['status']=='PASS' for r in acceptance), total=len(acceptance)),
        final_result_receipt=(FINAL/'receipt.json').as_posix())
    save('research/PROJECT_STATUS.json', status)
    pi = Path('research/PI_REVIEW.md')
    marker = '# 本地目标研究：完整冻结网格与最终差距复核'
    old = pi.read_text(encoding='utf-8')
    if marker not in old:
        pi.write_text(old.rstrip()+'\n\n'+marker+'\n\n'+headline+'\n\n'
            '六个500k训练与20800独立回合已完成，全部种子纳入；200布局及动态实例配对没有扩张独立分母。'
            '没有持续认证，完整外部桥接及实时目标仍未通过。候选创新贡献未成立，不追加无目的训练。'
            '完整验收差距与下一技术优先级见 FINAL_DELIVERY_REPORT.md。研究目标未标记完成。\n', encoding='utf-8')
    print(dict(reports=[p.as_posix() for p in reports], scientific_goal_achieved=False,
        goal_marked_complete=False, success_delta_pp=100*delta), flush=True)


if __name__ == '__main__':
    main()
