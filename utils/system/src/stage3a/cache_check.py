"""Paired temporal cache equivalence across motion, observations and detection."""
import json
import sys
from pathlib import Path
from time import perf_counter
from types import MethodType
import numpy as np
from src.stage2.safety import VehicleFilter
from src.stage2.experiment import save_json
from .env import RecoveryEnv


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);cfg=json.loads(Path('configs/stage3a.json').read_text())
    errors=[];samples=[]
    for seed in [1200,1229,1240]:
        a=RecoveryEnv(cfg,'lookahead_common_filter','evaluation');b=RecoveryEnv(cfg,'lookahead_common_filter','evaluation')
        oa,_=a.reset(seed=seed);ob,_=b.reset(seed=seed)
        b.safety.prepare=MethodType(VehicleFilter.prepare,b.safety);b.safety.signature=None;ob=b.observe()
        for i in range(140):
            obs_error=float(np.max(np.abs(oa-ob)));assert obs_error<1e-6
            f_error=float(np.max(np.abs(a.safety.pack['features']-b.safety.pack['features'])));assert f_error<1e-6
            t=perf_counter();oa,ra,ta,xa,ia=a.step(a.lookahead_action());cached=1000*(perf_counter()-t)
            t=perf_counter();ob,rb,tb,xb,ib=b.step(b.lookahead_action());reference=1000*(perf_counter()-t)
            error=float(np.max(np.abs(a.ego-b.ego)));action_error=float(np.max(np.abs(a.prev_u-b.prev_u)))
            assert error<1e-7 and action_error<1e-7 and (ta,xa)==(tb,xb)
            samples.append(dict(seed=seed,tick=i,cached_ms=cached,reference_ms=reference,state_error=error,action_error=action_error,
                features_error=f_error,observed_edges=len(a.belief.active),detected=a.belief.detected_ever))
            errors.append(error)
            if ta or xa:break
    save_json(out/'steps.json',samples)
    save_json(out/'checks.json',dict(passed=True,paired_steps=len(samples),max_state_error=max(errors),
        max_action_error=max(s['action_error'] for s in samples),max_feature_error=max(s['features_error'] for s in samples),
        cached_mean_ms=float(np.mean([s['cached_ms'] for s in samples])),reference_mean_ms=float(np.mean([s['reference_ms'] for s in samples])),
        cache_keys='graph identity, legal active support, number of edge switches, absolute phase tick',
        policy_and_safety_parameters_unchanged=True))
    print((out/'checks.json').read_text())


if __name__=='__main__':main()
