"""Frozen SAC, original starts, measured CPU/IPC delays and complete outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from src.stage3a.analyze import csv_write
from src.stage3a.evaluate import runqueue_ns
from src.stage3b.geometry_audit import contact_audit
from src.stage2b.motion import move_batch, static_separation_lower
from src.stage3d.latency import LatencyEnv
from .env import ExecutionEnv
from .planner import Planner

METHODS = ['stage3d_handover', 'delay_aware_handover', 'delay_aware_feedback_backup']


def clean(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    if isinstance(obj, dict): return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    return obj


def episode(cfg, case, method, output):
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    baseline = method == METHODS[0]
    env = LatencyEnv(cfg, 'dynamic_terminal_handover') if baseline else ExecutionEnv(cfg, method)
    obs, _ = env.reset(options={'case_seed': case['seed']})
    initial = obs.copy(); reset_ms = env.observe_ms
    if baseline:
        model = SAC.load(cfg['stage3c_checkpoint'], device='cpu')
    else:
        env.planner = Planner(cfg, case['seed'])
    traces = []; waiting = 0.; terminal_ticks = []; interrupted = 0
    try:
        for step in range(cfg['max_steps']):
            x = env.ego.copy(); prev = env.prev_u.copy(); active = env.belief.active.copy(); update = dict(env.update)
            started, cpu0, queue0 = perf_counter(), process_time(), runqueue_ns()
            sense_ms = env.observe_ms
            if baseline:
                busy = env.tick*cfg['dt'] < env.busy_until_s-1e-12
                p0 = perf_counter()
                action = np.zeros(2) if busy else model.predict(obs, deterministic=True)[0]
                policy_ms = 0. if busy else 1000*(perf_counter()-p0)
                env.policy_ms = policy_ms
                obs, _, term, trunc, info = env.step(action)
                detail = dict(env.safety.detail)
                outcome = dict(success=info['goal'], collision=info['collision'], timeout=info['timeout'])
                controls = detail['actuation_segments']
                detail.pop('actuation_segments')
                chain = detail['delay_measured_ms']+detail['delay_recheck_ms']
                timing = dict(complete_chain_ms=chain, executor_ms=chain, feedback_compute_ms=0.,
                    planner_roundtrip_ms=0., ipc_ms=0., observation_time_s=step*cfg['dt'],
                    observation_ready_s=step*cfg['dt']+sense_ms/1000,
                    planner_start_s=step*cfg['dt']+sense_ms/1000,
                    planner_end_s=step*cfg['dt']+chain/1000,
                    next_application_s=step*cfg['dt']+detail['delay_actual_hold_ms']/1000,
                    planner_launched=detail['delay_decision_issued'], planner_accepted=detail['delay_action_accepted'],
                    stale_rejected=detail['delay_deadline_miss'], incompatible_rejected=False,
                    executor_deadline_miss=detail['delay_deadline_miss'], feedback_takeover=False,
                    switch_failure=not detail['delay_action_accepted'] and detail['delay_decision_issued'],
                    continuation_scope=detail['execution_mode'], selected_finite=False, selected_immediate=False,
                    observation_age_at_application_ms=detail['delay_actual_hold_ms'], application_state_error=None)
                nominal = info['nominal_action']
            else:
                u, timing = env.decide(obs)
                obs, outcome = env.advance(u)
                controls = outcome.pop('segments')
                nominal = env.nominal.tolist()
                detail = dict(execution_mode=timing['continuation_scope'], finite_recovery_valid=timing['selected_finite'],
                    executed_persistent_certified=False, invariant_backup_valid=False)
                term, trunc = outcome['success'] or outcome['collision'], outcome['timeout']
            elapsed = 1000*(perf_counter()-started)
            actual_terminal = bool(not len(active) and x[3] == 0. and prev[0] <= 0. and env.safety.static_margin(x[:2])[0] >= 0.)
            if actual_terminal: terminal_ticks.append(step)
            waiting += cfg['dt']*(env.ego[3] < .1)
            traces.append(clean(dict(t=step*cfg['dt'], state=x, state_after=env.ego.copy(),
                action=env.prev_u.copy(), previous_action=prev, nominal=nominal, actuation_segments=controls,
                active_support_edges=active, detected_ever=bool(env.belief.detected_ever), update=update,
                next_update=dict(env.update), sensing_ms=sense_ms, next_sensing_ms=env.observe_ms,
                timing=timing, online_ms=elapsed, cpu_ms=1000*(process_time()-cpu0),
                runqueue_ms=(runqueue_ns()-queue0)*1e-6, actual_terminal=actual_terminal,
                truth_covered=not env.hidden_exists or env.belief.covers(env.target),
                **outcome, **detail)))
            if term or trunc: break
    finally:
        if not baseline: env.planner.close()
    folder = Path(output); name = f'{case["id"]}_{method}'
    with gzip.open(folder/'traces'/f'{name}.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for row in traces: stream.write(json.dumps(row, separators=(',', ':'))+'\n')
    (folder/'events'/f'{name}.json').write_text(json.dumps(clean(dict(polygons=env.map.polygons,
        goal=env.goal, initial_observation=initial, original_start=traces[0]['state'], planner_process_separate=not baseline))), encoding='utf-8')
    segments = [s for z in traces for s in z['actuation_segments']]
    audit = contact_audit(folder, dict(case_id=case['id'], method=method, collision=outcome['collision'], hidden_exists=env.hidden_exists), segments, dict(cfg, dt=cfg['sub_dt']))
    static_contact = False; static_clear = True; min_static = None
    if outcome['collision']:
        minimums, bounds = [], []
        for s in traces[-1]['actuation_segments']:
            state, action = np.array(s['state']), np.array(s['action'])
            dense = move_batch(state, action, cfg['sub_dt']*np.linspace(0., 1., 1001), cfg['vmax'])
            minimums.append(float(min(static_separation_lower(env.map, p, cfg['vehicle_length'], cfg['vehicle_width']) for p in dense)))
            bounds.append(float(max(state[3],dense[-1,3])*(1+env.safety.radius*abs(action[1]))*cfg['sub_dt']/2000))
        min_static = min(minimums); static_contact = min_static <= 0
        static_clear = all(a > b for a,b in zip(minimums,bounds))
        dynamic_contact = audit['dense_min_dynamic_gap'] is not None and audit['dense_min_dynamic_gap'] <= 0
        audit['geometric_contact'] = bool(static_contact or dynamic_contact)
        audit['collision_class'] = 'geometric_contact' if audit['geometric_contact'] else 'conservative_flag_only' if static_clear and audit['collision_class'] != 'unresolved_flag' else 'unresolved_flag'
    times = np.array([z['timing']['complete_chain_ms'] for z in traces]); executor = np.array([z['timing']['executor_ms'] for z in traces])
    controls = np.array([s['action'] for s in segments]); changes = np.diff(np.r_[np.zeros((1,2)), controls], axis=0)
    tv = float(np.linalg.norm(changes/[3.5,1.3],axis=1).sum())
    row = clean(dict(case_id=case['id'], seed=case['seed'], split=case['split'], method=method,
        success=outcome['success'], collision=outcome['collision'], timeout=outcome['timeout'], hidden_exists=env.hidden_exists,
        steps=len(traces), sim_s=len(traces)*cfg['dt'], waiting_s=waiting, stalled_steps=sum(z['state_after'][3]<.1 for z in traces),
        final_goal_distance=float(np.linalg.norm(env.goal-env.ego[:2])), first_reveal_s=env.first_reveal,
        tv=tv, tv_per_s=tv/(len(traces)*cfg['dt']), mean_intervention=float(np.mean([np.linalg.norm((np.array(z['action'])-z['nominal'])/[3.5,1.3]) for z in traces])),
        mean_chain_ms=times.mean(), p95_chain_ms=np.percentile(times,95), chain_over100_steps=int((times>100).sum()),
        mean_executor_ms=executor.mean(), p95_executor_ms=np.percentile(executor,95), executor_over100_steps=int((executor>100).sum()),
        mean_online_ms=float(np.mean([z['online_ms'] for z in traces])), p95_online_ms=float(np.percentile([z['online_ms'] for z in traces],95)),
        reset_observation_ms=reset_ms, planner_launches=sum(z['timing']['planner_launched'] for z in traces),
        planner_accepted=sum(z['timing']['planner_accepted'] for z in traces), stale_rejected=sum(z['timing']['stale_rejected'] for z in traces),
        incompatible_rejected=sum(z['timing']['incompatible_rejected'] for z in traces), feedback_takeovers=sum(z['timing']['feedback_takeover'] for z in traces),
        continuation_failures=sum(z['timing']['switch_failure'] for z in traces),
        finite_steps=sum(z['timing']['selected_finite'] for z in traces), prefix_only_steps=sum(z['timing']['selected_immediate'] and not z['timing']['selected_finite'] for z in traces),
        original_start_terminal_reached=bool(terminal_ticks), first_terminal_s=terminal_ticks[0]*cfg['dt'] if terminal_ticks else None,
        persistent_certified_steps=0, terminal_residence_steps=len(terminal_ticks), minimum_support_edges=min(len(z['active_support_edges']) for z in traces),
        maximum_application_state_error=max([z['timing']['application_state_error'] or 0. for z in traces]),
        mean_ipc_ms=float(np.mean([z['timing']['ipc_ms'] for z in traces if z['timing']['planner_launched']])) if not baseline else 0.,
        truth_exclusions=sum(not z['truth_covered'] for z in traces), static_geometric_contact=static_contact, dense_min_static_gap=min_static,
        physical_rate_violation_steps=int(np.any(np.abs(changes)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1).sum()),
        trace=(folder/'traces'/f'{name}.jsonl.gz').as_posix(), policy_updates=0, **audit))
    return row


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/stage3e.json'); p.add_argument('--output',required=True)
    p.add_argument('--method',required=True,choices=METHODS); p.add_argument('--split',default='gate'); p.add_argument('--cases',nargs='+'); p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if os.name!='nt': os.nice(10)
    cfg=json.loads(Path(a.config).read_text()); folder=Path(a.output); folder.mkdir(parents=True,exist_ok=False)
    for name in ['traces','rows','events','source']: (folder/name).mkdir()
    source=[f for module in ['stage3e','stage3d'] for f in (Path('src')/module).glob('*') if f.suffix in ['.py','.c']]
    import shutil
    for f in source:
        dest=folder/'source'/f; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(f,dest)
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    (folder/'provenance.json').write_text(json.dumps(dict(command=os.sys.argv, source_sha256={f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in source},
        checkpoint=cfg['stage3c_checkpoint'],checkpoint_sha256=hashlib.sha256(Path(cfg['stage3c_checkpoint']).read_bytes()).hexdigest(),
        policy_updates=0,mode='measured_CPU_IPC_discrete_event',episode_executors=a.workers,maximum_processes=a.workers*(1 if a.method==METHODS[0] else 2)),indent=2))
    cases=[c for c in cfg[a.split+'_cases'] if not a.cases or c['id'] in a.cases]; assert cases
    rows=[]; start=perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(episode,cfg,c,a.method,str(folder)) for c in cases]
        for future in as_completed(futures):
            row=future.result(); rows.append(row)
            (folder/'rows'/f'{row["case_id"]}_{a.method}.json').write_text(json.dumps(row,indent=2))
            csv_write(folder/'summary.csv',sorted(rows,key=lambda r:r['case_id']))
            print(json.dumps({k:row[k] for k in ['case_id','method','success','collision_class','steps','mean_chain_ms','planner_accepted','feedback_takeovers']}),flush=True)
    (folder/'finished.json').write_text(json.dumps(dict(episodes=len(rows),wall_s=perf_counter()-start,policy_updates=0)))


if __name__=='__main__': main()
