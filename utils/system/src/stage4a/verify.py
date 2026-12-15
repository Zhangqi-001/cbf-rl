"""Causal execution, request/replay semantics and lawful recovery checks."""
import json
from pathlib import Path
import numpy as np
from src.stage3e.env import ExecutionEnv
from src.stage3e.execution import prediction
from .env import LearningEnv
from .reward import route_potential


def main():
    cfg=json.loads(Path('configs/stage4a.json').read_text());results=[]
    env=LearningEnv(cfg,'recovery_guided_sac')
    old=ExecutionEnv(cfg,'delay_aware_feedback_backup')
    initial,_=env.reset(options={'case_seed':1241});reference,_=old.reset(options={'case_seed':1241})
    assert np.array_equal(initial,reference) and np.array_equal(env.ego,old.ego)
    env.force_compute_ms=40.
    last=np.zeros(2);rewarded=0
    try:
        for i in range(36):
            before=env.ego.copy()
            obs,reward,term,trunc,info=env.step(np.array([.6,.2]))
            physical=np.array(env.last_record['physical_input'])
            expected=prediction(before,[physical],cfg)[-1]
            assert np.abs(expected-env.ego).max()<1e-7
            assert np.all(abs(physical-last)<=np.array([cfg['a_rate'],cfg['k_rate']])*.1+1e-8)
            if info['recovery_cost']:
                assert info['applied_meta']['source']=='planner'
                assert info['applied_meta']['origin_tick']<=i-2
                rewarded+=1
            assert obs.shape==(72,) and np.all(obs[-6:]==0.)
            assert env.last_record['truth_covered']
            last=physical
            if term or trunc:break
        assert rewarded>0,'No actual recovery-associated application was exercised'
        results.append(dict(check='physical_input_replay_and_reward_causality',steps=i+1,actual_rewarded_applications=rewarded,passed=True))
        # A new episode cannot inherit a previous queue, busy flag or reward ID.
        env.reset(options={'case_seed':1241})
        assert env.pending is None and env.scheduled is None and np.all(env.current==0.) and env.rewarded_origin is None
        env.force_compute_ms=500.
        for i in range(8):
            _,_,term,trunc,info=env.step(np.array([1.,-.4]))
            assert info['recovery_cost']==0.
            if term or trunc:break
        results.append(dict(check='late_unexecuted_plan_never_receives_recovery_reward',passed=True))
        point=np.array([14.199943515646565,14.771768896901799])
        # Synthetic disconnected-nearest-node example exercises the exact
        # numerical failure independently of a training policy's behavior.
        from types import SimpleNamespace
        nav=SimpleNamespace(cost=np.r_[np.full(8,np.inf),0.,1.],
            graph=SimpleNamespace(nodes=np.r_[point+np.zeros((8,2)),point[None,:]+[[3.,0.],[4.,0.]]]))
        a=route_potential(nav,point);b=route_potential(nav,point+[.02,-.01])
        assert np.isfinite([a,b]).all() and abs(a-b)<=np.hypot(.02,.01)+1e-12
        results.append(dict(check='finite_route_extension_and_physical_Lipschitz_bound',passed=True))
    finally:env.close()
    output=dict(all_passed=True,results=results,initial_72d_and_state_equal=True,
        hidden_truth_online='planner packets contain state, current legal support and command queue only')
    Path('results/stage4a_20261106/numerical_checks.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output))


if __name__=='__main__':main()
