"""Targeted safety invariants and equivalent vectorized distance checks."""
import copy
import json
import sys
from pathlib import Path
import numpy as np
from src.stage2.experiment import save_json
from src.stage2b.safety import DynamicRecoveryFilter
from src.unstructured_v1.geometry import move
from .env import RecoveryEnv


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('configs/stage3a.json').read_text())
    env=RecoveryEnv(cfg);obs,_=env.reset(seed=1023,options={'case_seed':1023})
    assert obs.shape==(72,) and np.all(obs[-6:]==0)
    safe=env.safety;p=safe.pack
    old=DynamicRecoveryFilter(cfg);old.prepare(env.belief,env.map)
    reference=old.evaluate(p['path']);actual=safe.evaluate(p['path'])
    error=max(float(np.max(np.abs(a.astype(float)-b.astype(float)))) for a,b in zip(reference,actual))
    assert error<1e-10
    diff=np.diff(np.r_[np.tile(env.prev_u,(1,p['controls'].shape[1],1)),p['controls']],axis=0)
    assert np.all(np.abs(diff)<=np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-9)
    dynerr=0.
    for t in [0,11,22,45]:
        for k in [0,8,26,29]:
            dynerr=max(dynerr,float(np.max(np.abs(move(p['path'][t,k],p['controls'][t,k],cfg['dt'],cfg['vmax'])-p['path'][t+1,k]))))
    assert dynerr<1e-9
    assert safe.prepare_view(env.ego,env.prev_u,env.belief,env.map) is p
    twin=copy.deepcopy(safe);twin.request=np.array([1.1,.2]);safe.request=twin.request.copy()
    nominal=np.array([1.,.2]);a,_=safe.solve(env.ego,nominal,env.prev_u,env.belief,env.map)
    env.truth_edge=(env.truth_edge+5)%len(env.graph.edges);env.target=np.array([19.,1.])
    b,_=twin.solve(env.ego,nominal,env.prev_u,env.belief,env.map)
    assert np.array_equal(a,b)
    q=safe.prepare_view(env.ego,env.prev_u,env.belief,env.map)
    assert q is not p and len(q['valid'])==58
    # Same support at a different tick must not reuse a time-dependent pack.
    env.belief.tick+=1
    q2=safe.prepare_view(env.ego,env.prev_u,env.belief,env.map)
    assert q2 is not q
    # Empty support persists as negative evidence; it is not reset to the prior.
    env.belief.active=np.empty(0,int)
    env.belief.transition(env.belief.tick+10)
    assert len(env.belief.active)==0
    save_json(out/'checks.json',dict(passed=True,distance_reference_error=error,dynamics_error=dynerr,
        rate_limits=True,truth_counterfactual=True,cache_time_and_consumption_invalidation=True,
        negative_evidence_persists=True,base_observation_width=72,base_feature_block_zero=True,
        horizon_s=4.6,terminal_departure_gate=False,frozen_test_executed=False))
    print((out/'checks.json').read_text())


if __name__=='__main__':main()
