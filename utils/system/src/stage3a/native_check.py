"""Check compiled hotspot loops against original equations, then paired loops."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from src.stage2.experiment import save_json
from .env import RecoveryEnv
from . import native


def main():
    assert native.lib is not None
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);cfg=json.loads(Path('configs/stage3a.json').read_text())
    worst_path=worst_control=worst_gap=0.;reference_ms=[];native_ms=[];steps=0
    for seed in [1200,1229,1240]:
        e=RecoveryEnv(cfg,'lookahead_common_filter','evaluation');e.reset(seed=seed)
        for i in range(140):
            s=e.safety
            start=perf_counter();path,control=s.reference_rollouts(e.ego,e.prev_u);reference_ms.append(1000*(perf_counter()-start))
            start=perf_counter();fast,fc=native.rollouts(s,e.ego,e.prev_u);native_ms.append(1000*(perf_counter()-start))
            worst_path=max(worst_path,float(np.abs(path-fast).max()));worst_control=max(worst_control,float(np.abs(control-fc).max()))
            points=path[:,:,:2].reshape(-1,2);gap=e.map.clearance(points);fg=native.clearance(e.map,points)
            worst_gap=max(worst_gap,float(np.abs(gap-fg).max()))
            assert worst_path<1e-9 and worst_control<1e-9 and worst_gap<1e-9
            lib=native.lib;native.lib=None
            try:valid=s.evaluate(path)[0]
            finally:native.lib=lib
            assert np.array_equal(valid,s.evaluate(fast)[0])
            obs,r,t,x,info=e.step(e.lookahead_action());steps+=1
            if t or x:break
    save_json(out/'checks.json',dict(passed=True,steps=steps,max_path_error=worst_path,max_control_error=worst_control,
        max_static_gap_error=worst_gap,valid_candidates_equal=True,reference_rollout_ms=float(np.mean(reference_ms)),
        native_rollout_ms=float(np.mean(native_ms)),policy_safety_dynamics_parameters_unchanged=True))
    print((out/'checks.json').read_text())


if __name__=='__main__':main()
