"""Necessary interface tests before the CPU-only matched evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import ROOT,OLD,CONFIG,read,save,runtime_setup,checkpoint
from .prepare import records
from .evaluate import ControlledEnv,controlled_episode,wall_episode


def folder(path):
    path.mkdir(parents=True,exist_ok=False)
    for sub in ['rows','traces','events']:(path/sub).mkdir()
    return path


def main():
    p=argparse.ArgumentParser();p.add_argument('--label',default='smoke');a=p.parse_args()
    runtime_setup();cfg=read('configs/stage4a.json');vcfg=read(CONFIG);checks=[]
    for case_id in ['static_0','f2_511_target','f2_620_target']:
        case=next(c for c in vcfg['cases'] if c['id']==case_id)
        output=folder(ROOT/a.label/case_id)
        row=controlled_episode(case,'frozen_sac','trace_frozen',output)
        original=read(OLD/'evaluation'/case['verification_split']/'frozen_sac/rows'/f'{case_id}_frozen_sac.json')
        before,after=records(original['trace']),records(row['trace'])
        n=min(len(before),len(after))
        error=max(float(np.abs(np.array(x['state_after'])-y['state_after']).max()) for x,y in zip(before,after))
        controls=max(float(np.abs(np.array(x['physical_input'])-y['physical_input']).max()) for x,y in zip(before,after))
        assert len(before)==len(after) and error<1e-7 and controls<1e-7,(case_id,len(before),len(after),error,controls)
        save(output/'row.json',row)
        checks.append(dict(check='donor_trace_self_reproduction',case_id=case_id,steps=n,max_state_error=error,max_control_error=controls,passed=True))
    case=next(c for c in vcfg['cases'] if c['id']=='f2_511_target')
    script=read(ROOT/'latency_scripts/trace_intervention'/f'{case["id"]}.json');states=[]
    for perturb in [False,True]:
        env=ControlledEnv(cfg,'frozen_sac',script,checkpoint(cfg,'frozen_sac'))
        env.reset(options={'case_seed':case['seed']});values=[]
        if perturb:
            solve=env.planner.solve
            def changed(packet):
                result=solve(packet)
                result['roundtrip_ms']+=10000.;result['compute_ms']+=10000.
                return result
            env.planner.solve=changed
        try:
            for i in range(60):
                env.transition();values.append(np.r_[env.ego,env.current])
            states.append(values)
        finally:env.close()
    assert np.array_equal(states[0],states[1])
    checks.append(dict(check='measured_duration_metadata_cannot_change_common_clock',steps=60,passed=True,
        note='Only timing metadata perturbed in a fixture; no CPU pressure or sleep injection.'))
    row=wall_episode(case,'frozen_sac',folder(ROOT/a.label/'actual_wall'))
    assert row['truth_exclusions']==row['physical_rate_violations']==0 and row['steps']>0
    save(ROOT/a.label/'actual_wall/row.json',row)
    checks.append(dict(check='actual_nonblocking_wall_episode',steps=row['steps'],wall_s=row['wall_s'],passed=True))
    save(ROOT/'verification_checks.json',dict(all_passed=True,results=checks,policy_updates=0,formal_episodes=False))
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
