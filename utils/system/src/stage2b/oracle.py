"""Offline-only avoidability references; never imported by online control."""
import argparse
import copy
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from src.stage2.experiment import DiagnosticEnv,normalized,save_json
from src.stage2.analyze import read_trace
from src.stage2.navigation import RouteFollower
from .safety import DynamicRecoveryFilter


class RecordedActions:
    def __init__(self,trace,cfg):
        self.trace=trace;self.index=0;self.radius=.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])
    def solve(self,state,nominal,previous,belief,map_):
        row=self.trace[self.index];self.index+=1
        keys=['qp_status','qp_infeasible','qp_numerical_failure','backup_used','backup_failure','intervention','backup_margin']
        return np.array(row['action']),{**{k:row[k] for k in keys},'rate_override':False,'safety_compute_ms':0.}


def true_future(env,steps):
    """Replay only the exogenous target RNG, holding no ego-dependent behavior."""
    c=env.cfg;edge=env.truth_edge;rng=copy.deepcopy(env.truth_rng)
    points=[env.target.copy()]
    for j in range(1,steps+1):
        tick=env.tick+j
        if tick%c['target_period_steps']==0:
            node=env.graph.edges[edge,1]
            following=env.graph.turn_successors([edge],np.deg2rad(c['target_max_turn_deg']))
            if not len(following):following=env.graph.outgoing[node]
            distances=np.linalg.norm(env.graph.ends[following]-[5.,8.],axis=1)
            p=np.exp(-(distances-distances.min())*2.5);p/=p.sum()
            edge=int(rng.choice(following,p=p))
        phase=(tick%c['target_period_steps'])/c['target_period_steps']
        points.append(env.graph.positions([edge],phase,env.truth_offset)[0])
    return np.array(points)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/stage2b.json'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(a.config.read_text());original=Path('results/stage2_20261105/main_v0')
    rows=[]
    ids=['f1_622_target','f2_511_target','f2_614_target','f2_617_target']
    for ident in ids:
        row=json.loads((original/'rows'/f'{ident}_route_naive.json').read_text());trace=read_trace(original,row)
        failure=next(i for i,z in enumerate(trace) if z['backup_failure'])
        reveal=round(row['first_reveal_s']/cfg['dt'])
        stop=next(i for i,z in enumerate(trace) if i>reveal and z['state'][3]<.01)
        indices={max(0,failure-10):'one_second_before_failure',reveal:'first_detection',failure:'first_recovery_failure',stop:'stationary'}
        env=DiagnosticEnv(cfg,'mechanism','sac_naive_occlusion');env.reset(seed=row['seed'],options={'case_seed':row['seed']})
        env.safety=RecordedActions(trace,cfg);actor=RouteFollower(cfg,env.legal())
        for i,z in enumerate(trace):
            assert np.allclose(env.ego,z['state'],atol=1e-7)
            if i in indices:
                safety=DynamicRecoveryFilter(cfg);safety.bind_navigation(actor,env.goal)
                safety.prepare(env.belief,env.map)
                path,controls=safety.rollouts(env.ego,env.prev_u,np.array(z['action']))
                legal_valid,legal_margin,_,_,_,_=safety.evaluate(path)
                future=true_future(env,safety.steps)
                available=min(safety.steps,len(trace)-i)
                recorded=np.array([trace[i+j-1]['target_evaluator'] for j in range(1,available+1)])
                assert np.allclose(future[1:available+1],recorded,atol=1e-8)
                safety.trees={float(t):cKDTree([point]) for t,point in zip(safety.times,future)}
                feasible,margins,dwell,immediate,parked,_=safety.evaluate(path)
                options=np.flatnonzero(feasible)
                goal_dist=np.linalg.norm(path[-1,:,:2]-env.goal,axis=1)
                choice=int(options[np.argmin(goal_dist[options])]) if len(options) else int(np.argmax(margins))
                record=dict(case_id=ident,seed=row['seed'],snapshot=indices[i],t=i*cfg['dt'],
                            ego=env.ego.tolist(),previous_action=env.prev_u.tolist(),target_evaluator=env.target.tolist(),
                            legal_support_count=len(env.belief.active),legal_valid_plans=int(legal_valid.sum()),
                            oracle_valid_plans=int(feasible.sum()),oracle_max_margin=float(margins.max()),
                            oracle_classification='finite_library_feasible' if len(options) else 'NOT_FOUND_UNRESOLVED',
                            oracle_keeps_same_distance_inflation=True,
                            best_states=path[:,choice].tolist(),best_controls=controls[:,choice].tolist(),
                            target_future_evaluator=future.tolist())
                rows.append(record)
            env.step(normalized(np.array(z['nominal']),cfg))
            assert np.allclose(env.target,z['target_evaluator'],atol=1e-8)
            if i>=max(indices):break
    save_json(a.output/'avoidability.json',rows)
    save_json(a.output/'summary.json',dict(snapshots=len(rows),oracle_feasible=sum(r['oracle_valid_plans']>0 for r in rows),
              legal_feasible=sum(r['legal_valid_plans']>0 for r in rows),
              no_plan_found_does_not_prove_inevitability=True,online_access=False))
    for r in rows:print(json.dumps({k:v for k,v in r.items() if k not in ['best_states','best_controls','target_future_evaluator']}),flush=True)


if __name__=='__main__':main()
