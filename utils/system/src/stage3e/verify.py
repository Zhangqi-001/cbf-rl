"""Focused queue, observation, physical-model and deadline checks."""
import json
from pathlib import Path
import numpy as np
from src.unstructured_v1.geometry import move
from src.stage3d.env import FixedSACEnv
from src.stage3d.latency import LatencyEnv
from src.stage3d.occupancy import CachedOccupancy
from .env import ExecutionEnv
from .execution import prediction, propagated


def main():
    cfg=json.loads(Path('configs/stage3e.json').read_text()); results={}
    parity=[]
    for seed in [1224,1000017]:
        old=FixedSACEnv(cfg,'dynamic_terminal_handover'); a,_=old.reset(options={'case_seed':seed})
        new=ExecutionEnv(cfg,'delay_aware_feedback_backup'); b,_=new.reset(options={'case_seed':seed})
        parity.append(dict(seed=seed,max_observation_error=float(np.abs(a-b).max()),width=len(a)))
    assert all(z['max_observation_error']==0 and z['width']==72 for z in parity)
    results['frozen_observation_reset_parity']=parity
    old=LatencyEnv(cfg,'dynamic_terminal_handover');old.force_delay_s=0.; old.reset(options={'case_seed':1000017})
    new=ExecutionEnv(cfg,'delay_aware_feedback_backup');new.reset(options={'case_seed':1000017})
    errors=[]
    for i in range(21):
        _,_,term,trunc,info=old.step(np.zeros(2))
        _,out=new.advance(np.asarray(info['executed_action']))
        errors.append(float(max(np.abs(old.ego-new.ego).max(),np.abs(old.target-new.target).max())))
        assert np.array_equal(old.belief.active,new.belief.active)
        assert info['collision']==out['collision']
        if term or trunc:break
    assert max(errors)<1e-10
    results['plant_target_and_support_parity']=dict(ticks=len(errors),max_error=max(errors))
    queue_tests=[]
    for state in [np.array([2.,8.,.2,0.]),np.array([2.,8.,-.3,1.3])]:
        controls=np.array([[.6,.15],[0.,.0],[-.6,-.15]])
        pred=prediction(state,controls,cfg);actual=[state.copy()]
        for u in controls:
            x=actual[-1].copy()
            for _ in range(5):x=move(x,u,cfg['sub_dt'],cfg['vmax'])
            actual.append(x)
        error=float(np.abs(pred-np.array(actual)).max());assert error<1e-10
        queue_tests.append(dict(initial=state.tolist(),maximum_error=error))
    results['queued_input_prediction']=queue_tests
    b=new.belief; occupancy=CachedOccupancy(new.graph,cfg);occupancy.update(b)
    errors=[]
    for lead in [1,2,9,10,11,20]:
        projected=propagated(b,b.tick+lead)
        errors.append(len(np.setxor1d(projected.active,occupancy.predict_ids(b.tick+lead))))
    assert max(errors)==0
    results['target_support_joint_prediction']=dict(leads=[1,2,9,10,11,20],symmetric_differences=errors)
    class FakePlanner:
        def __init__(self):self.calls=0
        def solve(self,p):
            self.calls+=1;prefix=np.asarray(p['prefix']);path=prediction(np.asarray(p['state']),prefix,cfg)
            return dict(apply_tick=p['apply_tick'],observation_tick=p['tick'],predicted_state=path[-1],predicted_previous=prefix[-1],
                path=np.tile(path[-1],(47,1)), controls=np.tile(prefix[-1],(46,1)),
                predicted_active=propagated(test.belief,p['apply_tick']).active, control=prefix[-1].copy(),roundtrip_ms=250.,
                compute_ms=249.,ipc_and_scheduling_ms=1.,policy_ms=0.)
    test=ExecutionEnv(cfg,'delay_aware_handover');obs,_=test.reset(options={'case_seed':1224});test.planner=FakePlanner()
    test.ego[3]=1.;test.current=np.array([.6,0.]);test.prev_u=test.current.copy();obs=test.observe()
    injected_state=test.ego.copy()
    states=[];timings=[]
    for i in range(3):
        u,timing=test.decide(obs);obs,_=test.advance(u);timings.append(timing);states.append(test.ego.tolist())
    assert [t['planner_launched'] for t in timings]==[True,False,False]
    assert timings[1]['stale_rejected'] and not any(t['planner_accepted'] for t in timings)
    expected=prediction(injected_state,np.tile([.6,0.],(3,1)),cfg)[-1]
    assert np.max(np.abs(test.ego-expected))<1e-10
    results['fixed_deadline_late_result']=dict(compute_ms=250.,launched=[t['planner_launched'] for t in timings],
        accepted=[t['planner_accepted'] for t in timings],stale_rejected=[t['stale_rejected'] for t in timings],physical_time_s=test.tick*cfg['dt'],states=states,
        injected_state_for_numerical_test_only=injected_state.tolist(),moving_prefix_error=float(np.max(np.abs(test.ego-expected))))
    results['all_passed']=True
    Path('results/stage3e_20261106/verification.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))

if __name__=='__main__':main()
