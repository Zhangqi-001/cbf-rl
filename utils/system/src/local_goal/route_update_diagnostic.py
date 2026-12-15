"""Lawful offline check of backup feasibility across recorded route updates."""
import argparse
from copy import copy
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, setup, csv_write
from .env import LocalEnv
from .forecast_route import ForecastRoute
from .exact_cache import install
from src.stage4a.cache import CachedFilter
from src.stage3e.execution import prediction
from src.stage3d import native


def route_values(safety,state,current,belief):
    safety.prepare(belief,safety.map)
    lead=prediction(state,[current],safety.cfg)[-1]
    path,controls=native.rollouts(safety,lead,current)
    begin=2*len(safety.policies)
    path,controls=path[:,begin:begin+3],controls[:,begin:begin+3]
    whole=np.concatenate([np.tile(state,(1,3,1)),path])
    margins=safety.adjusted(whole,belief.tick).min(axis=(0,2))
    rest=(path[-1,:,3]==0.) & (controls[-1,:,0]<=0.)
    return np.where(rest,margins,-np.inf)


def episode(row,cfg,parameters):
    env=LocalEnv(cfg,'frozen_sac',lambda p,planner:np.zeros(2))
    result=[]
    try:
        env.reset(options={'case_seed':row['seed']})
        route=ForecastRoute(env.navigator,env.belief,parameters)
        safety=CachedFilter(cfg,route,env.goal,'dynamic_terminal_handover')
        safety.map=env.map
        safety.proposal_action=np.zeros(2)
        with gzip.open(row['trace'],'rt',encoding='utf-8') as stream:
            records=[json.loads(line) for line in stream]
        for i,r in enumerate(records):
            update=r['timing']['forecast_route']['update']
            if update is None:
                continue
            b=copy(env.belief)
            b.tick=int(round(r['t']/cfg['dt']))
            b.active=np.array(records[i-1]['active_support_edges'],int) if i else env.belief.active.copy()
            b.memory=np.empty(0,int)
            b.expiry=np.zeros(len(b.graph.edges),int)
            b.detected_ever=bool(records[i-1]['detected_ever']) if i else env.belief.detected_ever
            import hashlib
            assert hashlib.sha256(b.active.tobytes()).hexdigest()==update['support_sha256']
            state,current=np.array(r['state']),np.array(r['physical_input'])
            before=route_values(safety,state,current,b)
            recomputed=route.update(b,state)
            assert recomputed['waypoint_sha256']==update['waypoint_sha256']
            after=route_values(safety,state,current,b)
            result.append(dict(case_id=row['case_id'],profile=row['profile'],mechanism=row['mechanism'],
                tick=b.tick,version=update['version'],old_route_best_margin=float(before.max()),
                new_route_best_margin=float(after.max()),old_route_finite=bool(before.max()>=-1e-6),
                new_route_finite=bool(after.max()>=-1e-6),
                actual_selected_finite=r['timing']['selected_finite'],
                actual_scope=r['timing']['continuation_scope'],
                online_hidden_truth_used=False,route_sha_reconstruction_exact=True))
        return result
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results/local_forecast_route_20261108/route_update_diagnostic')
    args=parser.parse_args()
    setup(False)
    install()
    assert native.lib is not None
    root=Path('results/local_forecast_route_20261108')
    cfg=read(root/'paired_v1/config.json')
    parameters=read('configs/local_forecast_route_20261108.json')['route_parameters']
    paths=sorted((root/'paired_v1/aligned_route').glob('*/rows/*.json'))
    paths+=sorted((root/'tracker_v1/aligned_route_tracker').glob('*/rows/*.json'))
    assert len(paths)==16
    details=[]
    for path in paths:
        details.extend(episode(read(path),cfg,parameters))
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    csv_write(out/'updates.csv',details)
    summary=[]
    for mechanism in ['aligned_route','aligned_route_tracker']:
        group=[r for r in details if r['mechanism']==mechanism]
        summary.append(dict(mechanism=mechanism,updates=len(group),
            old_route_finite=sum(r['old_route_finite'] for r in group),
            new_route_finite=sum(r['new_route_finite'] for r in group),
            finite_to_nonfinite_route_switches=sum(r['old_route_finite'] and not r['new_route_finite'] for r in group),
            lost_route_option_with_nonfinite_actual_selection=sum(r['old_route_finite'] and not r['new_route_finite'] and not r['actual_selected_finite'] for r in group)))
    save(out/'summary.json',summary)
    save(out/'definition.json',dict(episodes=16,scope='Three route feedback branches only; same observed support and current committed input',
        observed_route_reconstruction_exact=True,online_hidden_truth_used=False,
        offline_rollout_computation=True,new_actor_training_steps=0))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
