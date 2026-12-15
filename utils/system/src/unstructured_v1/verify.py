"""Small checks of physical/observation contracts; no performance claims."""
import argparse
import json
from pathlib import Path
import numpy as np
from gymnasium import Wrapper
from gymnasium.utils.env_checker import check_env
from .env import OcclusionEnv
from .geometry import move
from .heuristics import PotentialController
from .safety import ReferenceIntegratorQP


class WithoutTiming(Wrapper):
    def step(self,action):
        o,r,t,tr,i=self.env.step(action)
        return o,r,t,tr,{k:v for k,v in i.items() if not k.endswith('_ms')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();c=json.loads(Path(a.config).read_text());checks={}
    env=OcclusionEnv(c,'development','sac_proposed')
    check_env(WithoutTiming(env),skip_render_check=True)
    checks['gym_contract_without_wall_clock_info']=True
    x=move(np.array([2.,3.,0.,0.]),[0.,c['kmax']],.5,c['vmax'])
    assert np.array_equal(x,[2.,3.,0.,0.]);checks['no_zero_speed_yaw']=True
    x=move(np.array([2.,3.,0.,.2]),[-2.,0.],.5,c['vmax'])
    assert np.allclose(x,[2.01,3.,0.,0.]);checks['stop_event_distance']=True
    left=OcclusionEnv(c,'development','sac_proposed');right=OcclusionEnv(c,'development','sac_proposed')
    x,_=left.reset(seed=202);y,_=right.reset(seed=203)
    assert np.array_equal(x,y);checks['presence_pair_same_initial_observation']=True
    assert not any(k in vars(left.legal()) for k in ['target','truth_edge','hidden_exists','truth_rng'])
    checks['policy_view_excludes_truth']=True
    graph=left.graph;ids=np.arange(len(graph.edges));limit=np.deg2rad(c['target_max_turn_deg'])
    for edge in ids:
        v=graph.ends[edge]-graph.starts[edge];expected=[]
        for nxt in graph.outgoing[graph.edges[edge,1]]:
            w=graph.ends[nxt]-graph.starts[nxt];den=np.linalg.norm(v)*np.linalg.norm(w)
            if den<1e-12 or np.arccos(np.clip(v@w/den,-1,1))<=limit+1e-9:expected.append(nxt)
        assert np.array_equal(graph.turn_successors([edge],limit),np.asarray(expected,int))
    checks['cached_successors_equal_direct_all_edges']=len(ids)
    ref=ReferenceIntegratorQP();angle=np.linspace(-np.pi,np.pi,720,endpoint=False)
    for direction in np.c_[np.cos(angle),np.sin(angle)]:
        near=ref.L[ref.L@direction>=ref.ca]
        cross=near[:,0]*direction[1]-near[:,1]*direction[0]
        assert len(near)>=2 and cross.min()<=1e-8 and cross.max()>=-1e-8
    velocity,report=ref.solve(np.full(len(angle),2.),angle,np.array([1.,.3]))
    assert report['max_violation']<=1e-6 and np.isfinite(velocity).all()
    checks['reference_positive_basis_and_qp']=True
    for seed in [201,202,203,204,206]:
        o,_=env.reset(seed=seed);actor=PotentialController(c)
        for tick in range(25):
            u=actor.act(o,env.legal(),seed);o,r,t,tr,info=env.step(u)
            assert env.observation_space.contains(o) and info['truth_covered']
            if t or tr:break
    checks['short_rollout_truth_coverage']=True
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
