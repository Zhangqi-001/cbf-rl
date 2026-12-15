"""Per-case execution evidence, with request and physical divergence separated."""
import gzip,json
from collections import defaultdict
import numpy as np
from .common import ROOT,read,save,csv_write

def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(s) for s in stream]

def main():
    rows=[];cfg=read('configs/stage4b.json');case_ids={c['id'] for c in cfg['development_cases'] if c.get('layout') in [511,620,810005,810011]}
    for profile in ['trace_frozen','trace_intervention']:
        folder=ROOT/'evaluation/key'/profile
        for case in sorted(case_ids):
            base=trace(folder/'traces'/f'{case}_frozen_sac.jsonl.gz')
            for path in sorted((folder/'rows').glob(case+'_*.json')):
                z=read(path);tr=trace(folder/'traces'/f'{case}_{z["method"]}.jsonl.gz')
                first_control=next((a['t'] for a,b in zip(tr,base) if max(abs(np.array(a['physical_input'])-b['physical_input']))>1e-6),None)
                first_request=next((a['t'] for a,b in zip(tr,base) if a['timing'].get('proposal_request') is not None and b['timing'].get('proposal_request') is not None and
                    max(abs(np.array(a['timing']['proposal_request'])-b['timing']['proposal_request']))>1e-6),None)
                detection=next((a['t']+cfg['dt'] for a in tr if a['detected_ever']),None)
                rest=next((a['t']+cfg['dt'] for a in tr if a['t']>1 and a['state_after'][3]<.1),None)
                first_contact=z.get('first_dynamic_contact_s')
                rows.append(dict(profile=profile,case_id=case,method=z['method'],success=z['success'],geometric_contact=z['geometric_contact'],
                    timeout=z['timeout'],sim_s=z['sim_s'],first_detection_s=detection,first_rest_s=rest,
                    first_request_difference_s=first_request,first_control_difference_s=first_control,
                    first_dynamic_contact_s=first_contact,contact_after_rest=first_contact is not None and rest is not None and first_contact>rest,
                    no_valid_backup_steps=z['no_valid_backup_steps'],waiting_s=z['waiting_s'],
                    planner_accepted=z['planner_accepted'],stale_rejected=z['stale_rejected'],
                    continuation_failures=z['continuation_failures'],candidate_changes=z.get('candidate_changes',0)))
    csv_write(ROOT/'key_case_metrics.csv',rows)
    shown=[z for z in rows if z['case_id'] in ['f2_511_target','f2_620_target','new4a_810005_1','new4a_810011_1'] and z['method'] in ['frozen_sac','plain_sac_matched','intervention_only_sac','frozen_sac_recoursescorer','qcrac_sac']]
    lines=['## 四个关键失效案例','',
        '下表展示目标存在配置，两组脚本分别报告。首次请求变化与首次实际输入变化分开，避免把被拒绝或未生效请求解释成车辆机动。显露/停车取本步观测与state_after所在的t+dt边界，输入变化取state所在的t边界。空遮挡配对结果另见 key_case_metrics.csv。','',
        '| 配置 | 脚本 | 方法 | 结果 | 用时s | 显露s | 停车s | 首次实际输入差异s | 无备用步 |',
        '|---|---|---|---|---:|---|---|---|---:|']
    def f(x):return 'NA' if x is None else f'{x:.1f}'
    for z in shown:
        result='成功' if z['success'] else '实体接触' if z['geometric_contact'] else '超时' if z['timeout'] else '风险标记'
        lines.append(f'| {z["case_id"]} | {z["profile"]} | {z["method"]} | {result} | {z["sim_s"]:.1f} | {f(z["first_detection_s"])} | {f(z["first_rest_s"])} | {f(z["first_control_difference_s"])} | {z["no_valid_backup_steps"]} |')
    lines+=['','511 的停车后接触按实际几何审计与接触时刻判定；无备用本身不作接触标签。620 和 810011 的通行能力以终点完成和超时判定，安全停车不视为任务成功。810005 的路线变化以实际输入首次分歧及轨迹为证，名义请求变化单独保存。']
    (ROOT/'key_case_section.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    report=__import__('pathlib').Path('research/STAGE4B_EXPERIMENT_REPORT.md')
    if report.exists():
        text=report.read_text(encoding='utf-8').split('\n## 四个关键失效案例')[0]
        report.write_text(text+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    print({'key_metrics':len(rows),'shown':len(shown)})
if __name__=='__main__':main()
