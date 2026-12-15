"""A real control-path comparison against the previous controlled executor."""
import numpy as np
from src.stage4a_verification.evaluate import ControlledEnv
from .common import ROOT,read,save,setup,features
from .env import QueueEnv

def main():
    setup();import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1);cfg=read('configs/stage4b.json');model=SAC.load(cfg['stage3c_checkpoint'],device='cpu')
    checks=[]
    for case in [c for c in cfg['development_cases'] if c['seed'] in [1023,1241]]:
        script=read(f'results/stage4a_verification_20261106/latency_scripts/trace_frozen/{case["id"]}.json')
        old=ControlledEnv(cfg,'frozen_sac',script,cfg['stage3c_checkpoint']);new=None
        def callback(p,planner):return model.predict(p['observation'],deterministic=True)[0]
        new=QueueEnv(cfg,'frozen_sac',callback,script=script)
        old.reset(options={'case_seed':case['seed']});new.reset(options={'case_seed':case['seed']})
        error=0.;mismatches=[]
        try:
            for t in range(80):
                _,_,ot,ou,_=old.transition();_,_,nt,nu,_=new.transition()
                a,b=old.last_record,new.last_record
                e=float(np.max(abs(np.r_[a['state_after'],a['physical_input']]-np.r_[b['state_after'],b['physical_input']])))
                error=max(error,e)
                if e>1e-8 or a['timing']['continuation_scope']!=b['timing']['continuation_scope']:mismatches.append(t)
                assert (ot,ou)==(nt,nu)
                if ot or ou:break
            checks.append(dict(case_id=case['id'],steps=t+1,maximum_physical_difference=error,scope_mismatch_ticks=mismatches))
        finally:old.close();new.close()
    save(ROOT/'controlled_path_parity.json',checks)
    assert all(z['maximum_physical_difference']<1e-8 and not z['scope_mismatch_ticks'] for z in checks)
    print(checks)
if __name__=='__main__':main()
