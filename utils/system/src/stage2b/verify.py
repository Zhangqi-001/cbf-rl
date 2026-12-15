"""Focused checks for exact dynamics, rate-limited plans and dynamic dwell."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from src.unstructured_v1.geometry import move,Map
from src.stage2.safety import VehicleFilter
from src.stage2.navigation import RouteFollower
from src.stage2.experiment import DiagnosticEnv,save_json
from .motion import move_batch
from .safety import DynamicRecoveryFilter


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('configs/stage2b.json').read_text())
    rng=np.random.default_rng(194205)
    states=np.c_[rng.uniform(1,20,(256,2)),rng.uniform(-np.pi,np.pi,256),rng.uniform(0,2,256)]
    actions=np.c_[rng.uniform(-2,1.5,256),rng.uniform(-.65,.65,256)]
    actual=move_batch(states,actions,.1,2.)
    expected=np.array([move(x,u,.1,2.) for x,u in zip(states,actions)])
    assert np.max(np.abs(expected-actual))<1e-10
    env=DiagnosticEnv(cfg,'mechanism','sac_naive_occlusion');env.reset(seed=1023,options={'case_seed':1023})
    route=RouteFollower(cfg,env.legal());dynamic=DynamicRecoveryFilter(cfg);dynamic.bind_navigation(route,env.goal)
    u,status=dynamic.solve(env.ego,route.act(env.legal()),env.prev_u,env.belief,env.map)
    path,controls=dynamic.rollouts(env.ego,env.prev_u,u)
    change=np.diff(np.concatenate([np.tile(env.prev_u,(1,controls.shape[1],1)),controls],axis=0),axis=0)
    assert np.all(np.abs(change)<=np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-8)
    for tick in [0,10,30,45]:
        for branch in [0,1,len(dynamic.policies),controls.shape[1]-1]:
            assert np.allclose(move(path[tick,branch],controls[tick,branch],cfg['dt'],cfg['vmax']),path[tick+1,branch],atol=1e-9)
    twin=DynamicRecoveryFilter(cfg);twin.bind_navigation(route,env.goal)
    env.truth_edge=(env.truth_edge+5)%len(env.graph.edges);env.target=np.array([19.,1.])
    again,_=twin.solve(env.ego,route.act(env.legal()),env.prev_u,env.belief,env.map)
    assert np.allclose(u,again,atol=1e-10)
    # A stopped state safe for the old 2 s horizon is unsafe during the new dwell.
    map_=Map([[[15.,1.],[16.,1.],[16.,2.],[15.,2.]]],cfg['world'])
    parked=np.array([5.,5.,0.,0.])
    old=VehicleFilter(cfg,'naive');old.map=map_
    old.trees={float(t):cKDTree([[9.2-.8*t,5.]]) for t in old.times}
    old_valid,old_margin=old.recovery(parked,np.zeros(2))
    dynamic.map=map_
    dynamic.trees={float(t):cKDTree([[9.2-.8*t,5.]]) for t in dynamic.times}
    stationary=np.tile(parked,(len(dynamic.times),1,1))
    valid,margin,dwell,_,stopped,_=dynamic.evaluate(stationary)
    assert old_valid and stopped[0] and not valid[0] and dwell[0]<0
    result=dict(passed=True,vectorized_original_dynamics_error=float(np.max(np.abs(expected-actual))),
                all_plan_rate_limits=True,hidden_truth_counterfactual=True,
                old_two_second_stationary_valid=old_valid,old_margin=old_margin,
                new_stationary_dwell_valid=bool(valid[0]),new_dwell_margin=float(dwell[0]),
                finite_horizon_only=True,frozen_test_executed=False)
    save_json(out/'checks.json',result);print(json.dumps(result))


if __name__=='__main__':main()
