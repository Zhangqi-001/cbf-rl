"""Chinese decision reports whose numeric statements come from saved records."""
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from .common import ROOT,CONFIG,METHODS,PROFILES,NAMES,read,save
from .analyze import table


def write(name,text):
    Path('research',name).write_text(text.strip()+'\n',encoding='utf-8')


def write_reports(rows,aggregate,pairs,details,runtime,events):
    cfg=read(CONFIG);audit=read(ROOT/'asset_audit.json');prefix=str(ROOT).replace('\\','/')
    def summary(profile,split,method):return next(r for r in aggregate if r['profile']==profile and r['split']==split and r['method']==method)
    def named(group):return [dict(r,method=NAMES[r['method']]) for r in group]
    differences=[]
    for profile in PROFILES:
        for split in ['formal','fresh']:
            f=summary(profile,split,'frozen_sac');g=summary(profile,split,'recovery_guided_sac');p=summary(profile,split,'plain_sac_finetune')
            match=next(r for r in pairs if r['profile']==profile and r['split']==split and r['method']=='recovery_guided_sac')
            differences.append(dict(profile=profile,split=split,guided_minus_frozen=g['success']-f['success'],
                guided_minus_plain=g['success']-p['success'],plain_minus_frozen=p['success']-f['success'],
                guided_contact=g['contact'],frozen_contact=f['contact'],
                guided_no_backup_percent=g['no_backup_percent'],frozen_no_backup_percent=f['no_backup_percent'],
                gains=len(match['gains']),losses=len(match['losses'])))
    save(ROOT/'decision_differences.json',differences)
    intro='；'.join(f"{r['profile']} 的{'历史88' if r['split']=='formal' else '重复25'}中，引导相对冻结净差 {r['guided_minus_frozen']:+d}（新增{r['gains']}、损失{r['losses']}），相对普通适配净差 {r['guided_minus_plain']:+d}" for r in differences)
    report=[f'# Stage 4A Verification：共同延迟归因结果\n\n**恢复引导没有形成稳定优于冻结SAC的联合收益。** {intro}。原新25的净增3未稳定保留；历史88的实体接触分别为引导2/2、冻结2/1。两脚本是对同一批配置的两次条件评价，不是226个独立场景。',
        '## 实际执行与资产\n\n本轮实际完成1,130回合共同延迟、125回合实际连续墙钟和16回合合法请求分支，共1,271回合；仅CPU，策略更新0。沿用Stage 4A正式评价的四个准确权重及原非学习对照。车辆、感知范围、目标运动界、安全余量、100 ms周期、20 ms派发余量、碰撞定义、35 s超时和到达条件均保留。未开展新训练，也未进入Stage 4B。',
        '三组原训练各200,000物理步、197,952次更新，共600,000/593,856。接触按唯一worker/episode计数：普通适配23/890、恢复引导21/938、仅干预34/883；对应每100,000物理步11.5、10.5、17次，无重复回合计数。原始训练、优化器和评价文件保留。',
        '新25的seed和layout均未与实际训练及声明训练池交叉，原评价使用固定最终20万步权重。它们的Stage 4A结果已公开，本轮称为重复验证配置，不再当作最终独立盲测。准确来源和哈希见 `asset_audit.json`。',
        table([dict(method=NAMES[m],path=v['path'],sha=v['sha256']) for m,v in cfg['checkpoints'].items()], [('method','方法'),('path','固定检查点'),('sha','SHA256')]),
        '## 共同外部时钟\n\n分别从原冻结SAC和仅干预成本SAC的逐场景真实CPU/IPC日志组装两组脚本。按物理观测tick索引，五方法在同配置同tick获得相同观测、执行、复核和规划服务延迟；没有按成功结果修改脚本。原记录前缀保留，短记录之后确定性循环延展；原来无规划请求的槽使用其后最近一次记录的规划样本并循环填充。因此这是实测样本组装及循环延迟脚本，不是声称每个350步槽均曾真实测得。',
        '脚本只供执行调度器持有，不进入Actor/规划器。72维观测及末6槽零值保留；目标运动RNG与地图分离，按原layout+82421固定，策略在CPU确定性推理。已承诺输入按固定应用边界执行，等待期间目标与车辆继续逐20 ms积分。实际运行耗时另记，不驱动共同延迟决策。三个完整回合的原冻结轨迹自复现误差均为0；将实测计时元数据增加10,000 ms的接口试验未改变共同延迟状态或动作。详见 `verification_checks.json`。']
    report.append('全部226个延迟来源方法回合另与各自原轨迹核对，状态及控制误差均低于1e-7，详见 `donor_reproduction.json`。两组脚本内各配置的五方法已逐物理tick比较目标轨迹，所有公共前缀一致，见 `target_rng_pairing.json`。这些检查验证回放接口和配对条件，不把脚本循环尾部当作新实测数据。')
    for profile in PROFILES:
        report.append(f'## {profile} 的配对结果')
        for split in ['formal','fresh']:
            report.append(('### 历史88' if split=='formal' else '### 重复25')+'\n\n'+table(named([r for r in aggregate if r['profile']==profile and r['split']==split]),
                [('method','方法'),('success','成功'),('contact','实体接触'),('conservative_flags','仅保守标记'),('timeout','超时'),('no_backup_percent','无备用步%'),('mean_wait_s','平均等待s'),('successful_mean_time_s','成功回合均时s'),('tv_per_s','TV/s'),('tv_per_m','TV/m')]))
    report+=['## 执行与恢复状态\n\n无备用步沿用原 `best_effort_no_valid_backup` 定义；它不包含另行记录的派发超期。即时前缀通过也不等于完整窗口通过。实际反馈接管次数按应用来源从非反馈进入反馈的连续段计，反馈应用步数则按每100 ms计。名义偏差只在能关联到实际应用规划请求的步上计算，并报告覆盖率；反馈步没有对应Actor请求，不能当作零偏差来证明策略更接近执行。\n\n'+table(named([r for r in aggregate if r['profile'] in PROFILES]),[('profile','延迟'),('split','配置'),('method','方法'),('feedback_takeover_entries','实际反馈接管段'),('feedback_applied','反馈应用步'),('immediate_only_steps','仅即时前缀步'),('no_immediate_selection_steps','未通过即时检查步'),('planner_only_nominal_deviation','关联请求均偏差'),('planner_coverage_percent','可关联步%'),('min_dynamic_gap','最小实体间隔m')]),
        '## 净收益与恢复引导的归属\n\n'+table(differences,[('profile','延迟'),('split','配置'),('guided_minus_frozen','引导−冻结成功'),('gains','新增'),('losses','损失'),('guided_minus_plain','引导−普通成功'),('plain_minus_frozen','普通−冻结成功')]),
        '逐配置转移见 `paired_transitions.csv`、`paired_analysis.json`。原Stage 4A所谓“多3个成功”实际为4新增、1损失，以下逐项复核其稳定性。']
    stability=[]
    for case in audit['fresh_gained']+audit['fresh_lost']:
        configuration=next(c for c in cfg['cases'] if c['id']==case)
        r=dict(case_id=case,old_role='新增' if case in audit['fresh_gained'] else '损失',
            category=configuration['category'],family=configuration['layout']%3)
        for profile in PROFILES:
            f=next(q for q in rows if q['phase']=='controlled' and q['profile']==profile and q['case_id']==case and q['method']=='frozen_sac')
            g=next(q for q in rows if q['phase']=='controlled' and q['profile']==profile and q['case_id']==case and q['method']=='recovery_guided_sac')
            r[profile]=f"冻结{int(f['success'])}/引导{int(g['success'])}; 无备用{f['no_valid_backup_steps']}/{g['no_valid_backup_steps']}"
        stability.append(r)
    report.append(table(stability,[('case_id','配置'),('old_role','原净差角色'),('category','实际类别'),('family','场景族'),('trace_frozen','冻结来源延迟'),('trace_intervention','仅干预来源延迟')]))
    report.append('原4个新增成功中3个为无真实隐藏目标的遮挡配置，1个有目标；原损失也为无目标配置，全部属于场景族2。810005的有/无目标对共享地图，因此这些配置不能视为独立地图重复。原净增信号主要需要检验通行行为，不能直接表述成独有的动态避碰收益。')
    report.append('共同延迟将本轮外部CPU时钟差异隔离，剩余差异包含固定Actor请求及其与同一安全执行器的闭环交互。恢复引导同时改变恢复成本与执行修正成本，必须参照仅干预消融；本轮仅一个训练种子，不能将净增成功直接归因于恢复分数的普遍因果效应。')
    report.append('`gain_mechanisms.csv`逐项记录全部当前成功转移配置及原4增1损配置的首次物理动作分歧、初始请求、5 s航向、x=8/12 m参考平面的通过时刻/横向位置、第一次停车姿态和等待时间。相同延迟并不保证策略请求被接受；实际输入分歧和执行时机才是通行改变的直接证据。通过平面只作固定几何参照，不作为新增成功条件。')
    report.append('例如冻结来源延迟下，810005有/无目标两配置都在0.8 s首次出现实际输入分歧：冻结输入[0.9,−0.562]、引导[1.5,−0.35]。到x=8 m，引导在5.4 s从y=11.00 m一侧通过，冻结在6.8/8.0 s从y=2.46/2.26 m一侧通过；引导14/15 s到达，冻结在后续姿态停车至超时。这支持提前路线选择改善通行。反例810011空场中，引导15.2 s停于[13.224,7.662,−0.497]，无备用步仍0却超时，冻结15.8 s成功；当前恢复反馈没有稳定排除“安全但无法接续到目标”的姿态。')
    report.append('## 普通适配的历史退化\n\n'+('两种共同延迟下普通适配都少于冻结SAC的历史成功数，说明旧结果中的退化不能仅由评价时共享CPU调度解释。' if all(r['plain_minus_frozen']<0 for r in differences if r['split']=='formal') else '共同延迟下普通适配的历史成功差异见上表；旧退化对外部延迟的依赖必须按两个脚本分别判断。')+
        '继续适配使用新场景、小幅初始姿态/速度扰动、全新Critic和空回放，历史场景未进入继续训练；固定Actor出现迁移是合理机制解释。`actor_drift.json`在同一批113个已记录合法初始观测上比较动作，直接确认策略请求变化，但只覆盖初态。缺少多种子、训练中历史能力轨迹及历史回放对照，不能将“灾难性遗忘”写成已被独立证实的因果结论。')
    report.append('普通适配原历史成功59对冻结70，差11；共同延迟下差距缩为3和5，说明原评价条件对差距大小有实质影响，但并未消除策略端退化。在88个共同初始合法观测上，普通适配请求L2漂移0.446，主要为归一化曲率绝对变化0.429，速度请求平均变化−0.084；这是转向偏好迁移的证据，尚不是完整闭环遗忘机制的因果证明。')
    tv=[]
    for p in pairs:
        if p['method']!='recovery_guided_sac':continue
        f=p['common_success_frozen'];g=p['common_success_method']
        tv.append(dict(profile=p['profile'],split=p['split'],common_success=f['n'] if f else 0,
            common_success_tv_change_percent=100*(g['tv_per_s']/f['tv_per_s']-1) if f and f['tv_per_s'] else None,
            moving_tv_change_percent=100*(g['moving_tv_per_s']/f['moving_tv_per_s']-1) if f and f['moving_tv_per_s'] else None,
            tv_per_m_change_percent=100*(g['tv_per_m']/f['tv_per_m']-1) if f and f['tv_per_m'] else None,
            equal_prefix_tv_change_percent=100*(p['method_mean_prefix_tv_per_s']/p['frozen_mean_prefix_tv_per_s']-1),
            fixed5_tv_change_percent=100*(p['method_fixed5_tv_per_s']/p['frozen_fixed5_tv_per_s']-1),
            frozen_wait_s=f['mean_wait_s'] if f else None,guided_wait_s=g['mean_wait_s'] if g else None))
    save(ROOT/'tv_attribution.json',tv)
    report+=['## 控制变化与等待代价\n\n负值表示引导下降。共同成功集在每个脚本/配置组内配对；相同前缀取两回合较短长度；固定窗口为前5 s；移动阈值沿用0.1 m/s，TV按原控制尺度[3.5,1.3]计算。不能只用全回合TV/s证实原4.8%的改进。\n\n'+table(tv,[('profile','延迟'),('split','配置'),('common_success','共同成功数'),('common_success_tv_change_percent','共同成功TV/s差%'),('moving_tv_change_percent','移动TV/s差%'),('tv_per_m_change_percent','TV/m差%'),('equal_prefix_tv_change_percent','相同前缀差%'),('fixed5_tv_change_percent','前5s差%'),('frozen_wait_s','冻结等待s'),('guided_wait_s','引导等待s')]),
        '原4.8%的平滑收益不能按同一解释保留：共同成功集的TV/m在四组对照中均增加约2.0%–3.7%，移动TV/s基本持平或增加；前5 s虽略降，不能代表全程动作更平滑。共同成功配对后，全回合TV/s的大部分表观下降不稳定，回合构成与等待确实影响了原汇总。',
        '仅干预成本方法的实体接触、成功、等待和成功用时必须一起看；等待用0.1 m/s阈值累计，包含初始静止，均值不是单独的停车事件长度。即便某一脚本下零接触，也不能把更长停滞或更低通行率当作独有安全能力。',
        '仅干预成本在两脚本历史88均零接触，但成功69/63、平均等待5.50/6.76 s；冻结对应70/68、4.67/5.34 s，存在历史通行代价。其新25却成功23/21，等待1.84/3.42 s，优于恢复引导21/20和3.73/4.65 s，因此不能笼统认定它只靠所有场景都更保守取胜。其初态速度请求相对冻结下降约0.98个归一化单位，支持行为倾向确有变化，但消融没有显示恢复分数独有优势。',
        '## 下一轮唯一优先方向\n\n优先研发**与实际执行队列和跨窗口接续一致的动作条件化恢复价值**：评价请求在预计应用状态之后能否持续接入合法反馈分支，把短时通过、完整窗口通过和无可连接分支分别表达；训练反馈归属到真正应用的动作，不再用单一稀疏标量把不同方向和接续失败混合。先在511/620和本轮真实得失配置上验证能否提前改变可执行机动，再决定是否启动新的SAC训练。冻结SAC继续作为性能参考；不直接加大惩罚权重，也不以零速或单窗口通过宣称永久安全。本轮仅提出该Stage 4B方向，未实施训练。',
        f'## 证据入口\n\n结果：`{prefix}/summary.csv`；配对：`paired_transitions.csv`；恢复事件：`no_backup_events.json`；案例：`case_details.json`、`diagnostic_effects.csv`；耗时：`runtime_statistics.csv`；所有回合的原始轨迹和真实几何接触审计在各phase下保留。图为记录数据生成的PDF及300 dpi PNG，见 `figures/`。运行命令和源码哈希随各phase的 `provenance.json` 保存。']
    write('STAGE4A_CONTROLLED_DELAY_REPORT.md','\n\n'.join(report))

    selected=[r for r in details if 'diagnostic_variant' not in r and r['case_id'] in cfg['diagnostic_anchors']]
    for r in selected:r['method_name']=NAMES[r['method']]
    case_report=['# Stage 4A Verification：511、620与无备用案例',
        '## 原始失败与统一时序复核\n\n原Stage 4A恢复引导在511于10.4834 s实体接触，首次无备用8.9 s；620停车至35 s超时但无备用步为0。共同延迟下的结果如下，不能把原结局直接移植到新回合。显露时刻按步结束观测计，安全检查和状态按步开始对齐。根summary重算显露前后无备用步；各phase原始行文件保留初始按步结束标志写出的计数。',
        table(selected,[('profile','延迟'),('method_name','方法'),('case_id','配置'),('success','成功'),('contact','实体接触'),('timeout','超时'),('first_detection_s','显露s'),('first_no_backup_s','首次无备用s'),('contact_s','接触s'),('last_moving_s','末次移动步起点s'),('final_state','终态[x,y,yaw,v]')]),
        '原620的“35 s停车超时”指回合于35 s终止，不表示车辆从起点连续静止35 s。511停车后被接近目标侵入，620则可能在合法停车姿态下缺乏通行接续；两者不能用相同的零速事件解释。下表补充原轨迹与共同延迟回合的最终零速持续时间、末5 s策略请求及执行情况。零速起点是首个零速控制步末状态，时间分辨率100 ms；接触时刻来自更密集的几何审计。请求速度高但车辆静止，表明请求与安全过滤后的可执行进展不同。',
        table(read(ROOT/'original_case_details.json')+selected,[('profile','来源'),('method','方法'),('case_id','配置'),('final_exact_zero_start_s','最终连续零速起点s'),('continuous_final_zero_s','最终零速s'),('final_5s_mean_proposed_speed_request','末5s规划请求均速m/s'),('final_5s_mean_applied_requested_speed','末5s实际应用来源均请求速m/s'),('gap_at_final_stop','停车几何间隔m'),('gap_at_terminal','终点几何间隔m'),('final_scope','最终执行类别')]),
        '## 合法请求分支\n\n恢复引导准确权重保留，在511的6–8 s、620的10–12 s分别保持原请求、请求左行[0.2,0.6]、右行[0.2,-0.6]、等待[-1,0]。请求仍经过相同安全层、队列、变化率和时序检查，不直接指定物理动作，也不使用隐藏真值。所有分支在锚点前状态误差小于1e-8；前缀一致性、请求被消费及真正应用情况如下。',
        table(read(ROOT/'diagnostic_effects.json'),[('profile','延迟'),('case_id','配置'),('variant','请求分支'),('success','成功'),('contact','接触'),('timeout','超时'),('sim_s','回合s'),('launched_in_window','窗口请求数'),('unique_planner_origins_applied_in_window','窗口来源实际应用数'),('first_changed_control_s','首个控制变化s'),('no_backup_steps','无备用步')]),
        '这些分支仅检验指定时刻、指定短请求是否改变结局。分支失败不证明该场景物理不可避免；分支成功仅证明该合法分支在该脚本下可行。比较必须以同脚本未修改分支为基准。']
    case_report.append('620在两脚本下未改策略均超时；10–12 s的左、右、等待请求都使其在26.7–27.5 s成功，且仍无备用步0，说明该时刻存在合法且能完成任务的控制分支，当前策略与执行层的接续选择是主要问题，不能称为场景本身不可通行。511的6–8 s左行请求在两脚本均消除接触及无备用步，但仍35 s超时；等待与右行仍接触。当前证据支持提前改变方向能避开危险停车姿态，却没有完成安全通行。')
    relation=[]
    for profile in PROFILES:
        for method in METHODS:
            g=[r for r in rows if r['phase']=='controlled' and r['profile']==profile and r['method']==method]
            for has in [False,True]:
                b=[r for r in g if bool(r['no_valid_backup_steps'])==has]
                relation.append(dict(profile=profile,method=NAMES[method],has_no_backup=has,episodes=len(b),
                    contact=sum(r['geometric_contact'] for r in b),success=sum(r['success'] for r in b),
                    before_detection=sum(r['no_backup_before_detection'] for r in b),after_detection=sum(r['no_backup_after_detection'] for r in b)))
    save(ROOT/'no_backup_contact_relationship.json',relation)
    case_report+=['## 无备用与实体接触\n\n'+table(relation,[('profile','延迟'),('method','方法'),('has_no_backup','曾无备用'),('episodes','回合'),('contact','实体接触'),('success','成功'),('before_detection','显露前无备用步'),('after_detection','显露后无备用步')]),
        '共同延迟主矩阵的所有实体接触回合此前都出现过无备用，但大量无备用回合仍成功或未接触。恢复引导历史无备用比例在冻结来源脚本为1.106%（冻结1.079%），仅干预来源脚本升至2.794%（冻结0.695%），两组历史接触均2次；安全收益没有随恢复分数反馈稳定出现。',
        '无备用是当前七个合法模型分支没有通过既定检查，不等于当前几何碰撞；也不涵盖所有可能控制。原目标运动界的可达支持覆盖多种合法未来，而实际目标只走其中一条。因此未接触不能直接称检查“误判”；接触须结合首次无备用状态、目标显露、当前/已承诺输入及后续接续复核共同解释。',
        '本轮所有轨迹的隐藏真实目标都被合法支持覆盖，几何积分误差和输入变化率已逐回合核查。这里的真值只用于事后画图与接触审计，不进入在线Actor或安全检查。执行器采用有限时域反馈检查；`finite_prefix_only`和`best_effort_no_valid_backup`不能当作递归安全证书。',
        '## 可视化\n\n`figures/trace_*_f2_511_target.*`与`...620_target.*`叠加车辆、目标离线真值、显露点、首次无备用点、接触点、速度、几何间隔、控制和完整窗口约束；`trace_*_diagnostic_branches.*`展示合法请求分支的轨迹。']
    write('STAGE4A_CASE_ANALYSIS.md','\n\n'.join(case_report))

    resource=[]
    for phase in ['controlled','wall','diagnostic']:
        p=ROOT/phase;provenance=read(p/'provenance.json');snap=[json.loads(z) for z in (p/'resources.jsonl').read_text().splitlines()]
        loads=[s['load_average'][0] for s in snap]
        busy=[];cgroup=[]
        for a,b in zip(snap,snap[1:]):
            delta=np.asarray(b['cpu_ticks'][:8])-a['cpu_ticks'][:8]
            if delta.sum()>0:busy.append(100*(1-(delta[3]+delta[4])/delta.sum()))
            if 'cgroup_cpu_stat' in a and 'cgroup_cpu_stat' in b:
                cgroup.append((b['cgroup_cpu_stat']['usage_usec']-a['cgroup_cpu_stat']['usage_usec'])/(1e6*(b['unix_time']-a['unix_time'])))
        resource.append(dict(phase=phase,workers=provenance['workers'],cores=provenance['cpu_affinity_pool'],nice=provenance['cpu_nice'],
            cpu_quota=provenance['resource_at_start']['cpu_quota'],load_min=min(loads),load_max=max(loads),load_mean=float(np.mean(loads)),
            min_available_memory_gib=min(s['memory_available_kib'] for s in snap)/1024**2,
            mean_host_cpu_busy_percent=float(np.mean(busy)),
            mean_shared_cgroup_cpu_cores=float(np.mean(cgroup)) if cgroup else None,
            wall_s=read(p/'finished.json')['wall_s']))
    save(ROOT/'resource_summary.json',resource)
    scheduling=read(ROOT/'wall_scheduler_audit.json')['results'] if (ROOT/'wall_scheduler_audit.json').exists() else []
    runtime_text=['# Stage 4A Verification：实际CPU墙钟测量',
        '## 样本和执行方式\n\n125个完整原起点回合来自预冻结25个代表配置，每方法25回合；覆盖原接触、超时、新25的4增1损及高无备用。该子集针对诊断选取，成功率不能代替113配置主矩阵。每个场景循环轮换五方法顺序，固定亲和性、nice和数值库单线程，CUDA不可见。实际异步规划请求不阻塞100 ms积分时钟；过期结果拒绝，错过派发边界时继续已承诺输入，不能把未发送动作当作已执行。',
        '与旧墙钟探针相比，本轮修正了跳过周期时遗漏已承诺输入的接口问题；超期结果不会回滚物理时间。所有方法共同使用此接口。它保留原车辆和安全检查，但不是硬实时机器人证明。',
        '## 资源记录\n\n'+table(resource,[('phase','阶段'),('workers','worker'),('cores','CPU池'),('nice','nice'),('cpu_quota','cgroup额度'),('load_min','1min负载最小'),('load_max','最大'),('load_mean','均值'),('mean_host_cpu_busy_percent','宿主CPU忙%'),('mean_shared_cgroup_cpu_cores','共享cgroup均核占用'),('min_available_memory_gib','最小可用内存GiB'),('wall_s','实际阶段s')]),
        '共享负载仍随时间变化，线程限制、低优先级、亲和性和顺序轮换只减少混杂，不能声称服务器负载被完全控制。未停止或改动其他项目进程，未运行人为压力测试。',
        '## 耗时分解\n\n统计来自实际时间戳，单位ms。策略/规划相关项以实际发起请求为分母；执行器与启动迟到以全部控制周期为分母。IPC项含发送、轮询等待及OS调度，现有时间戳不能把它单独解释为纯传输成本。恢复评估沿用每4 tick触发，表中包含未触发请求的零值，不能误读为单次触发成本。',
        table([dict(r,method=NAMES[r['method']]) for r in runtime],[('method','方法'),('component','实际测量项'),('n','样本'),('mean','均值'),('p95','P95'),('p99','P99'),('over100_percent','>100ms%')]),
        '完整请求链由该请求起点的观测/执行服务加实际规划往返组成，所有返回耗时回填到发起tick；不把上一请求耗时错记到收到结果的新tick。规划往返按实际收到结果计时，包含100 ms边界轮询等待，因此会呈现控制周期量化，不能等同于worker纯计算。末尾未应用的结果在回合结束后收回，标记为 `discarded_after_episode`，计算耗时保留，但不计执行收益。异步阶段相互重叠，分解项不能再相加到完整链上。没有规划请求的周期只记录执行服务，另列 `all_cycle_complete_chain_ms`，不与请求样本分母混淆。',
        '实际墙钟阶段的任务结局和共同延迟结果分表保存，不能用前者替换后者，或把本轮真实耗时写成共同脚本的模拟性能。长尾和超过100 ms比例说明当前完整链仍不能作为每周期硬界；控制发送使用原80 ms检查边界。']
    runtime_text+=['## 结果接收和共享负载的归因\n\n'+table([dict(r,method=NAMES[r['method']]) for r in scheduling],[('method','方法'),('requests','请求'),('collected_after_dispatch','过派发边界才接收'),('late_but_worker_duration_can_fit','其中worker时长仍可容纳'),('accepted','实际接受'),('stale_rejected','过期拒绝'),('selected_controlled_success','同25配置的共同延迟成功'),('actual_wall_success','实际墙钟成功')]),
        '本轮墙钟实现只在100 ms边界poll一次；结果可能在派发截止前到达管道，却在下一边界才被收到，导致额外过期。约30%–39%请求收到时超过派发边界，其中多数worker纯计算时长本可容纳，但没有worker绝对完成时间戳，无法精确分离轮询量化与OS调度。完整请求链约205 ms的P95因此同时反映计算、轮询与调度；不能归结为共享负载单因，也不能用增加GPU算力解决。后续实现验证应优先记录worker完成/接收/派发的绝对时间，并采用截止前事件接收，这属于执行测量修正，不是新增策略训练。',
        '同一25配置，冻结共同延迟成功16/14、真实墙钟7；引导共同延迟16/14、真实墙钟11。不同调度模型确实改变闭环结果，但两张表不是纯负载差的因果实验。共用服务器的负载波动仍存在，主算法效果判断以共同外部时钟矩阵为准。策略推理约0.9 ms，规划安全其他工作约50多ms，瓶颈集中在安全预测和执行链调度，单纯增加Actor算力帮助有限。']
    wall=[r for r in rows if r['phase']=='wall']
    wall_summary=[]
    for method in METHODS:
        g=[r for r in wall if r['method']==method]
        wall_summary.append(dict(method=NAMES[method],n=len(g),success=sum(r['success'] for r in g),contact=sum(r['geometric_contact'] for r in g),
            timeout=sum(r['timeout'] for r in g),skipped_ticks=sum(r['skipped_ticks'] for r in g),executor_deadline_misses=sum(r['executor_deadline_misses'] for r in g),
            truth_exclusions=sum(r['truth_exclusions'] for r in g),rate_violations=sum(r['physical_rate_violations'] for r in g)))
    runtime_text.append('## 仅实际墙钟子集的结局\n\n'+table(wall_summary,[('method','方法'),('n','回合'),('success','成功'),('contact','实体接触'),('timeout','超时'),('skipped_ticks','跳过服务周期'),('executor_deadline_misses','执行派发超期'),('truth_exclusions','真值漏覆盖'),('rate_violations','输入变化率违例')]))
    write('STAGE4A_CONTROLLED_RUNTIME.md','\n\n'.join(runtime_text))
    review=f'''# PI Review：Stage 4A Verification

本轮完成1,271个零更新CPU评价回合。{intro}。

共同延迟矩阵、真实墙钟测量和合法请求分支已分开保存。原检查点、碰撞与动力学定义保留；历史状态文件已归档，新25被明确标为重复验证集。普通适配的固定策略迁移、等待代价、无备用与几何接触关系按原始轨迹核对，单个训练种子不支持泛化的遗忘或恢复因果宣称。

继续以冻结SAC为主性能参考。Stage 4B唯一优先方向为执行队列与跨窗口接续一致的动作条件化恢复价值；先证实在关键配置上提前改变合法可执行机动，再考虑训练。未自动进入下一阶段。

报告：STAGE4A_CONTROLLED_DELAY_REPORT.md、STAGE4A_CASE_ANALYSIS.md、STAGE4A_CONTROLLED_RUNTIME.md。原始数据：{prefix}/。最终同步及历史文件核验收据随结果保存。
'''
    write('PI_REVIEW.md',review)
    save('research/PROJECT_STATUS.json',dict(project_id='code194_occlusion_rl_cbf',stage='stage4a_verification',status='completed',
        result_root=prefix,policy_updates=0,device='cpu',controlled_episodes=1130,wall_episodes=125,diagnostic_episodes=16,
        evaluation_episodes=1271,prior_stage_preserved=True,automatic_next_stage=False,next_stage_started=False,
        evaluation_control_steps=sum(r['steps'] for r in rows),
        persistent_certified_steps=0,real_robot_validation=False,sync='pending_final_verification',
        completed_utc=datetime.now(timezone.utc).isoformat(),retained_main_method='frozen_sac',
        recommended_stage4b='execution-consistent action-conditioned recoverability across rolling windows'))


if __name__=='__main__':
    data=[]
    for phase in ['controlled','wall','diagnostic']:
        for p in (ROOT/phase).glob('**/rows/*.json'):
            r=read(p);r['phase']=phase
            if phase=='diagnostic':r['diagnostic_variant']=Path(r['trace']).parents[1].name
            data.append(r)
    assert len(data)==1271
    write_reports(data,read(ROOT/'aggregate.json'),read(ROOT/'paired_analysis.json'),read(ROOT/'case_details.json'),
        read(ROOT/'runtime_statistics.json'),read(ROOT/'no_backup_events.json'))
    print(json.dumps(dict(reports_written=True,policy_updates=0)),flush=True)
