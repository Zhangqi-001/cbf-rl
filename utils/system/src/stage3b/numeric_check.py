"""Recover the failed worker state and separate trig cancellation from execution."""
import copy
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from src.unstructured_v1.geometry import move
from .env import PrimitiveEnv
from .numeric import roundoff_tolerance,state_error


def prefix_parity():
    root=Path('results/stage3b_20261105');old=root/'numeric_guard_attempt_28656'/'decisions.jsonl.gz';new=root/'formal_primitive_post_filter'/'decisions.jsonl.gz'
    keys=['step','worker','case_seed','episode_tick','request_slot','executed_slot','action','physical_mask_before','finite_recovery_valid','collision']
    count=0
    with gzip.open(old,'rt') as left,gzip.open(new,'rt') as right:
        for a,b in zip(left,right):
            a,b=json.loads(a),json.loads(b)
            assert all(a[k]==b[k] for k in keys),(count,a,b)
            count+=1
            if count==28000:break
    assert count==28000
    result=dict(compared_recorded_decisions=count,compared_fields=keys,exact_match=True,
        purpose='Numeric diagnostic and worker watchdog changes preserve the original recorded control prefix')
    (root/'numeric_fix_prefix_parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


def main():
    root=Path('results/stage3b_20261105');source=root/'numeric_guard_attempt_28656'
    with gzip.open(source/'decisions.jsonl.gz','rt') as stream:
        rows=[json.loads(line) for line in stream if json.loads(line)['worker']==1]
    start=max(i for i,z in enumerate(rows) if z['episode_tick']==1);rows=rows[start:]
    cfg=json.loads((source/'config.json').read_text());env=PrimitiveEnv(cfg,'primitive_post_filter','evaluation')
    env.reset(options={'case_seed':rows[0]['case_seed']})
    for row in rows:env.step(row['request_slot'])
    candidates=[]
    for slot in range(9):
        e=copy.deepcopy(env);s=e.safety;s.selected_slot=slot;p=s.pack;i=s.slot_pack['indices'][slot]
        nominal=p['controls'][0,i] if i>=0 else np.zeros(2);state=e.ego.copy();u,_=s.solve(state,nominal,e.prev_u,e.belief,e.map)
        predicted=np.array(s.detail['predicted_next_state']);actual=state.copy()
        for _ in range(round(cfg['dt']/cfg['sub_dt'])):actual=move(actual,u,cfg['sub_dt'],cfg['vmax'])
        a,k=u;v=state[3];dt=cfg['dt'];active=dt
        if a<0:active=min(active,v/-a)
        elif a>0:active=min(active,(cfg['vmax']-v)/a)
        vn=np.clip(v+a*active,0,cfg['vmax']);distance=v*active+.5*a*active**2+vn*(dt-active);half=k*distance/2
        travel=distance*np.sinc(half/np.pi);stable=state.copy()
        stable[:2]+=travel*np.array([np.cos(state[2]+half),np.sin(state[2]+half)]);stable[2]=(state[2]+2*half+np.pi)%(2*np.pi)-np.pi;stable[3]=vn
        error=float(state_error(predicted,actual));assert error<=roundoff_tolerance(k)
        candidates.append(dict(slot=slot,executed_slot=s.detail['executed_slot'],state=state.tolist(),action=u.tolist(),
            predicted=predicted.tolist(),actual_five_substeps=actual.tolist(),stable_reference=stable.tolist(),
            prediction_execution_error=error,prediction_stable_error=float(np.abs(predicted-stable).max()),
            execution_stable_error=float(np.abs(actual-stable).max()),
            floating_cancellation_bound=float(roundoff_tolerance(k))))
    result=dict(source=str(source),last_recorded_step=rows[-1]['step'],worker=1,case_seed=env.case_seed,episode_tick=env.tick,candidates=candidates)
    (root/'numeric_execution_diagnosis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prefix-parity',action='store_true');args=parser.parse_args()
    prefix_parity() if args.prefix_parity else main()
