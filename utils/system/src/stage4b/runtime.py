"""Timestamp-based runtime attribution, separate from controlled-delay outcomes."""
import gzip,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,csv_write

def main():
    folder=ROOT/'wall';assert (folder/'completed.json').exists()
    values=defaultdict(lambda:defaultdict(list));outcomes=defaultdict(list)
    for path in (folder/'rows').glob('*.json'):z=read(path);outcomes[z['method']].append(z)
    for path in (folder/'traces').glob('*.jsonl.gz'):
        method=next(m for m in outcomes if path.name.endswith('_'+m+'.jsonl.gz'))
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                q=json.loads(line)['timing']
                for key in ['wall_executor_service_ms','feedback_compute_ms','measured_observation_ms','start_lateness_ms','receive_ms','complete_chain_ms']:
                    values[method][key].append(q.get(key,0.))
    for path in (folder/'events').glob('*_jobs.json'):
        method=next(m for m in outcomes if path.name.endswith('_'+m+'_jobs.json'))
        for z in read(path):
            for key in ['actor_ms','value_selection_ms','compute_ms','roundtrip_ms']:
                values[method][key].append(z[key])
            values[method]['safety_other_ms'].append(max(0.,z['compute_ms']-z['total_policy_ms']))
            values[method]['ipc_scheduling_wait_ms'].append(max(0.,z['roundtrip_ms']-z['compute_ms']))
            values[method]['completion_to_receipt_ms'].append(1000*(z['parent_received_s']-z['worker_completed_s']))
    rows=[]
    for method,metrics in sorted(values.items()):
        for key,v in metrics.items():rows.append(dict(method=method,measurement=key,n=len(v),mean_ms=float(np.mean(v)),p95_ms=float(np.percentile(v,95)),p99_ms=float(np.percentile(v,99)),over100_pct=float(np.mean(np.array(v)>100)*100)))
    csv_write(ROOT/'runtime.csv',rows);save(ROOT/'runtime.json',dict(measurements=rows,outcomes=outcomes))
    lines=['# Stage4B 实际运行耗时','',
        '服务器nvidia-smi标识为 NVIDIA GeForce RTX 4090，驱动报告显存49140 MiB，与任务附件所列5090不同。GPU用于神经网络拟合和两组正式SAC，CPU进行仿真与安全预测；在线墙钟策略在CPU推理。远端项目使用8个逻辑CPU亲和性、低优先级及单个活跃GPU learner，未停止其他科研作业。共同延迟评价统一在本地Windows CPU执行，真实墙钟评价单独在服务器执行。','',
        '## 实际墙钟结果','',
        '| 方法 | 回合 | 成功 | 实体接触 | 超时 | 执行截止超时步 | 平均等待s |','|---|---:|---:|---:|---:|---:|---:|']
    for method,v in sorted(outcomes.items()):
        lines.append(f'| {method} | {len(v)} | {sum(z["success"] for z in v)} | {sum(z["geometric_contact"] for z in v)} | {sum(z["timeout"] for z in v)} | {sum(z["executor_deadline_misses"] for z in v)} | {np.mean([z["waiting_s"] for z in v]):.2f} |')
    lines+=['','## 时间分解','',
        '| 方法 | 测量项 | n | 均值ms | P95ms | P99ms | >100ms% |','|---|---|---:|---:|---:|---:|---:|']
    for z in rows:lines.append(f'| {z["method"]} | {z["measurement"]} | {z["n"]} | {z["mean_ms"]:.3f} | {z["p95_ms"]:.3f} | {z["p99_ms"]:.3f} | {z["over100_pct"]:.2f} |')
    lines+=['','## 解释','',
        'actor_ms/value_selection_ms分别测基础Actor和新增多候选价值推理。safety_other_ms为工作进程总计算减策略推理，包含原安全预测；IPC项同时包含OS调度与收包等待，不能解释为纯数据传输。',
        'receive_ms包含截止前事件等待；wall_executor_service_ms含该等待、观测与执行服务；complete_chain_ms还包含完整规划往返，不是单个100ms周期的纯计算成本。报告逐周期截止失败和过期拒绝，不以完整链超过100ms直接推断车辆未受控。',
        '工作进程完成、父进程收包和实际派发均保存单调时钟绝对时间，墙钟起点提供Unix时间映射。事件收包不再仅在下一控制边界轮询。预留15ms执行服务属于调度分配，实际耗时超出仍由原截止逻辑拒绝，不称硬实时保证。',
        '墙钟场景为四个关键目标存在配置加一个静态配置，区别于固定脚本的统一评价。共享服务器负载随时间变化，墙钟结果用于执行一致性与成本诊断，不与离散事件仿真回合混合计算成功率。',
        '正式墙钟评测使用4个并行回合，共享本项目8个逻辑CPU集合；测得时延包含评测自身的并发竞争，不当成单车独占CPU的延迟。',
        '训练吞吐与显存峰值见两组models/*/run.json，分支生成耗时见recourse_data/shard_*.json，预训练耗时见models/recourse*/receipt.json，CPU/共享负载快照见wall/resources_{before,after}.json。']
    lines+=['','普通组保留已启动的同步回放拷贝，QCRAC采用张量值一致的异步拷贝。两组SAC训练墙钟不能直接归因于算法效率；在线推理与执行链成本使用上述共同主机的真实墙钟分项实测。']
    Path('research/STAGE4B_RUNTIME_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print({'wall_episodes':sum(len(v) for v in outcomes.values()),'runtime_rows':len(rows)})
if __name__=='__main__':main()
