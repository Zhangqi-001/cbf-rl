"""Fixed SAC paired closed loops, full online timing and complete raw traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from src.stage3a.evaluate import runqueue_ns
from src.stage3a.analyze import csv_write
from src.stage3b.geometry_audit import contact_audit
from src.stage2b.motion import move_batch, static_separation_lower
from .env import FixedSACEnv


def episode(cfg, case, method, output, stochastic=False):
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    torch.manual_seed(case['seed']+194307)
    if cfg.get('stage3d_latency', False):
        from .latency import LatencyEnv
        env = LatencyEnv(cfg, method)
    else:
        env = FixedSACEnv(cfg, method)
    obs, _ = env.reset(options={'case_seed': case['seed']})
    initial = obs.copy()
    model = SAC.load(cfg['stage3c_checkpoint'], device='cpu')
    trace, infos = [], []
    initial_finite = bool(env.safety.pack['valid'].any())
    initial_invariant = bool(env.safety.pack.get('invariant_valid', np.zeros(1, bool)).any())
    initial_static = bool(env.safety.pack.get('static_valid', env.safety.pack['valid']).any())
    for step in range(cfg['max_steps']):
        state, target, update = env.ego.copy(), env.target.copy(), dict(env.update)
        support = env.belief.active.copy()
        p = env.safety.pack
        q0, c0, t0 = runqueue_ns(), process_time(), perf_counter()
        p0 = perf_counter()
        busy = cfg.get('stage3d_latency', False) and env.tick*cfg['dt'] < env.busy_until_s-1e-12
        action = np.zeros(2) if busy else model.predict(obs, deterministic=not stochastic)[0]
        policy_ms = 0. if busy else 1000*(perf_counter()-p0)
        if cfg.get('stage3d_latency', False):
            env.policy_ms = policy_ms
        obs, reward, term, trunc, info = env.step(action)
        online, cpu, queue = 1000*(perf_counter()-t0), 1000*(process_time()-c0), (runqueue_ns()-q0)*1e-6
        detail = dict(env.safety.detail)
        detail.update(t=step*cfg['dt'], state=state.tolist(), state_after=env.ego.tolist(),
            action=info['executed_action'], nominal=info['nominal_action'], request=np.asarray(action).tolist(),
            target_before_evaluator=target.tolist(), target_evaluator=env.target.tolist() if env.hidden_exists else None,
            update=update, next_update=dict(env.update), collision=info['collision'], truth_covered=info['truth_covered'],
            active_support_edges=support.tolist(), online_ms=online, cpu_ms=cpu, runqueue_ms=queue, policy_ms=policy_ms,
            observation_ms=info['observation_ms'], algorithm_chain_ms=policy_ms+info['observation_ms']+info['safety_compute_ms'])
        trace.append(detail)
        infos.append(info)
        if term or trunc:
            break
    out = Path(output)
    name = f'{case["id"]}_{method}'
    with gzip.open(out/'traces'/f'{name}.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for row in trace:
            stream.write(json.dumps(row, separators=(',', ':'))+'\n')
    (out/'events'/f'{name}.json').write_text(json.dumps(dict(polygons=[p.tolist() for p in env.map.polygons],
        goal=env.goal.tolist(), initial_observation=initial.tolist(), graph_edges=len(env.graph.edges))), encoding='utf-8')
    audit_trace = [segment for z in trace for segment in z['actuation_segments']] if cfg.get('stage3d_latency') else trace
    audit_cfg = dict(cfg, dt=cfg['sub_dt']) if cfg.get('stage3d_latency') else cfg
    audit = contact_audit(out, dict(case_id=case['id'], method=method, collision=info['collision'], hidden_exists=env.hidden_exists), audit_trace, audit_cfg)
    static_contact = False
    if info['collision']:
        last = audit_trace[-1]
        dense = move_batch(np.array(last['state'])[None, :], np.array(last['action'])[None, :],
            audit_cfg['dt']*np.linspace(0, 1, 1001), cfg['vmax'])
        static_contact = bool(min(static_separation_lower(env.map, x, cfg['vehicle_length'], cfg['vehicle_width']) for x in dense) <= 0)
    controls = np.array([z['action'] for z in trace])
    changes = np.diff(np.r_[np.zeros((1, 2)), controls], axis=0)
    tv = float(np.linalg.norm(changes/[3.5, 1.3], axis=1).sum())
    seconds = len(trace)*cfg['dt']
    finite = np.array([z['finite_recovery_valid'] for z in trace], bool)
    invariant = np.array([z.get('invariant_backup_valid', False) for z in trace], bool)
    losses = np.flatnonzero((~finite[1:]) & finite[:-1])+1
    iloss = np.flatnonzero((~invariant[1:]) & invariant[:-1])+1
    timing = np.array([z['online_ms'] for z in trace])
    row = dict(case_id=case['id'], seed=case['seed'], split=case['split'], method=method, stochastic=stochastic,
        success=info['goal'], collision=info['collision'], timeout=info['timeout'], hidden_exists=env.hidden_exists,
        steps=len(trace), sim_s=seconds, travel_time_s=seconds if info['goal'] else None,
        waiting_s=info['waiting_time'], stall_steps=sum(i['stalled'] for i in infos),
        tv=tv, tv_per_second=tv/seconds, mean_intervention=float(np.mean([i['intervention'] for i in infos])),
        initial_finite_valid=initial_finite, initial_invariant_valid=initial_invariant,
        initial_static_backup_valid=initial_static,
        initial_support_edges=len(trace[0]['active_support_edges']),
        first_absence_s=next((z['t'] for z in trace if z.get('absence_observed')), None),
        terminal_valid_steps=sum(z.get('dynamic_terminal_pass', False) for z in trace),
        persistent_certified_steps=sum(z.get('executed_persistent_certified', False) for z in trace),
        minimum_support_edges=min(len(z['active_support_edges']) for z in trace),
        first_full_pool_empty_s=next((z['t'] for z in trace if not z['valid_plans']), None),
        first_invariant_valid_s=next((z['t'] for z in trace if z.get('invariant_backup_valid')), None),
        first_invariant_loss_s=float(iloss[0]*cfg['dt']) if len(iloss) else None,
        finite_loss_transitions=len(losses), invariant_loss_transitions=len(iloss),
        finite_invalid_steps=int((~finite).sum()), invariant_valid_steps=int(invariant.sum()),
        static_backup_valid_steps=sum(z.get('static_backup_valid', False) for z in trace),
        static_backup_loss_transitions=sum(trace[i-1].get('static_backup_valid', False) and not trace[i].get('static_backup_valid', False) for i in range(1, len(trace))),
        terminal_failure_steps=sum(z.get('terminal_failure', True) for z in trace),
        cbf_attempts=sum(z.get('cbf_attempted', False) for z in trace),
        cbf_enforced_steps=sum(z.get('cbf_enforced', False) for z in trace),
        invariant_cbf_steps=sum(z.get('cbf_enforced', False) and z.get('dynamic_cbf_enforced', False) and z.get('invariant_backup_valid', False) for z in trace),
        static_cbf_steps=sum(z.get('cbf_enforced', False) and z.get('static_backup_valid', False) for z in trace),
        finite_dynamic_cbf_steps=sum(z.get('dynamic_cbf_enforced', False) for z in trace),
        qp_calls=sum(z.get('qp_calls', 0) for z in trace), qp_infeasible_steps=sum(z.get('qp_infeasible', False) for z in trace),
        qp_numerical_failure_steps=sum(z.get('qp_numerical_failure', False) for z in trace),
        qp_nonlinear_rejections=sum(z.get('qp_nonlinear_rejections', 0) for z in trace),
        constraint_slack=sum(z.get('constraint_slack', 0.) for z in trace),
        unexpected_support_edges=sum(z.get('occupancy_audit', {}).get('unexpected_current_edges', 0) for z in trace),
        overlap_new_edges=sum(z.get('occupancy_audit', {}).get('overlap_new_edges', 0) for z in trace),
        overlap_queries=sum(z.get('occupancy_audit', {}).get('overlap_queries', 0) for z in trace),
        discarded_stale_backup_steps=sum(z.get('handover', {}).get('discarded', False) for z in trace),
        certified_collision_flags=sum(z['collision'] and z.get('invariant_backup_valid', False) for z in trace),
        finite_certified_collision_flags=sum(z['collision'] and z['finite_recovery_valid'] for z in trace),
        static_geometric_contact=static_contact,
        dynamic_geometric_contact=bool(audit['dense_min_dynamic_gap'] is not None and audit['dense_min_dynamic_gap'] <= 0),
        static_contact_with_valid_backup=bool(static_contact and trace[-1].get('static_backup_valid', False)),
        truth_exclusions=sum(not i['truth_covered'] for i in infos),
        rate_violation_steps=int(np.any(np.abs(changes)>np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt']+1e-7, axis=1).sum()),
        mean_online_ms=float(timing.mean()), p95_online_ms=float(np.percentile(timing, 95)), over100_steps=int((timing>100).sum()),
        mean_cpu_ms=float(np.mean([z['cpu_ms'] for z in trace])), mean_queue_ms=float(np.mean([z['runqueue_ms'] for z in trace])),
        first_reveal_s=env.first_reveal, **audit)
    if cfg.get('stage3d_latency'):
        row.update(latency_model='measured_chain_20ms_slots_100ms_deadline_shifted_recheck',
            delay_accepted_steps=sum(z['delay_action_accepted'] for z in trace),
            delay_hold_steps=sum(not z['delay_action_accepted'] for z in trace),
            delay_deadline_miss_steps=sum(z['delay_deadline_miss'] for z in trace),
            mean_actual_hold_ms=float(np.mean([z['delay_actual_hold_ms'] for z in trace])),
            mean_charged_chain_ms=float(np.mean([z['delay_measured_ms'] for z in trace])))
        row.update(delay_busy_steps=sum(not z['delay_decision_issued'] for z in trace),
            delay_decision_steps=sum(z['delay_decision_issued'] for z in trace),
            latency_model='measured_chain_with_cross_cycle_cpu_busy_and_no_stale_queue')
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/stage3d.json')
    p.add_argument('--output', required=True)
    p.add_argument('--method', required=True)
    p.add_argument('--split', default='regression_development')
    p.add_argument('--cases', nargs='+')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--stochastic', action='store_true')
    a = p.parse_args()
    if os.name != 'nt':
        os.nice(10)
    cfg = json.loads(Path(a.config).read_text(encoding='utf-8'))
    if a.split == 'latency':
        cfg['stage3d_latency'] = True
    folder = Path(a.output)
    folder.mkdir(parents=True, exist_ok=False)
    for name in ['rows', 'traces', 'events']:
        (folder/name).mkdir()
    (folder/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    source = [p for module in ['stage2', 'stage2b', 'stage3a', 'stage3b', 'stage3c', 'stage3d', 'unstructured_v1']
              for p in (Path('src')/module).glob('*.py')]
    source += list(Path('src/stage3d').glob('*.c'))
    hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source}
    (folder/'provenance.json').write_text(json.dumps(dict(command=os.sys.argv, checkpoint=cfg['stage3c_checkpoint'],
        checkpoint_sha256=hashlib.sha256(Path(cfg['stage3c_checkpoint']).read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(Path(a.config).read_bytes()).hexdigest(), source_sha256=hashes,
        policy_updates=0, device='cpu', stochastic=a.stochastic), indent=2), encoding='utf-8')
    cases = [dict(c, split=c['split'] if a.split == 'formal' else a.split) for c in cfg[a.split+'_cases'] if not a.cases or c['id'] in a.cases]
    assert cases, 'No matching cases'
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        tasks = [pool.submit(episode, cfg, c, a.method, str(folder), a.stochastic) for c in cases]
        for future in as_completed(tasks):
            row = future.result()
            rows.append(row)
            (folder/'rows'/f'{row["case_id"]}_{a.method}.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
            csv_write(folder/'summary.csv', sorted(rows, key=lambda r: r['case_id']))
            print(json.dumps(row), flush=True)
    (folder/'finished.json').write_text(json.dumps(dict(episodes=len(rows), wall_s=perf_counter()-started, policy_updates=0)), encoding='utf-8')


if __name__ == '__main__':
    main()
