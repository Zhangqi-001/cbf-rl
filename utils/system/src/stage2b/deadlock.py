"""Static departure reserve diagnostic; no target truth is consulted."""
import json
from pathlib import Path
import numpy as np
from src.stage2.analyze import read_trace
from src.stage2.experiment import save_json
from src.unstructured_v1.geometry import Map
from .motion import move_batch


def departure_reserve(map_, states, previous, cfg):
    """Five executable 1.6 s forward departures from each parked pose.

    Only known static geometry is checked. This does not certify dynamic
    occupancy after the already checked dwell interval.
    """
    states=np.atleast_2d(states);previous=np.atleast_2d(previous)
    n=len(states);branches=5;steps=16;dt=cfg['dt']
    x=np.repeat(states,branches,axis=0)
    last=np.repeat(previous,branches,axis=0)
    initial=x[:,:2].copy();path=[x.copy()]
    curves=np.tile(np.linspace(-cfg['kmax'],cfg['kmax'],branches),n)
    rate=np.array([cfg['a_rate'],cfg['k_rate']])*dt
    for _ in range(steps):
        desired=np.c_[1.8*(1.2-x[:,3]),curves]
        lo=np.maximum([cfg['amin'],-cfg['kmax']],last-rate)
        hi=np.minimum([cfg['amax'],cfg['kmax']],last+rate)
        u=np.clip(desired,lo,hi)
        x=move_batch(x,u,dt,cfg['vmax']);last=u
        path.append(x.copy())
    path=np.array(path)
    gap=(map_.clearance(path[:,:,:2].reshape(-1,2))-.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])-cfg['safety_margin']).reshape(steps+1,-1)
    interval=np.maximum(path[:-1,:,3],path[1:,:,3])
    speeds=np.maximum(np.r_[interval[:1],interval],np.r_[interval,interval[-1:]])
    margins=(gap-speeds*dt/2).min(axis=0)
    displacement=np.linalg.norm(path[-1,:,:2]-initial,axis=1)
    feasible=(margins>=-1e-6)&(displacement>=.35)
    return feasible.reshape(n,branches).sum(axis=1),margins.reshape(n,branches).max(axis=1)


def main():
    import sys
    run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    cfg=json.loads((run/'config.json').read_text());rows=[]
    for p in sorted((run/'rows').glob('*dynamic*.json')):
        row=json.loads(p.read_text())
        if row['success']:continue
        trace=read_trace(run,row)
        geom=json.loads((run/'events'/f'{row["case_id"]}_{row["method"]}.json').read_text())
        map_=Map(geom['polygons'],cfg['world'])
        t=trace[-1]
        count,margin=departure_reserve(map_,np.array(t['state_after']),np.array(t['action']),cfg)
        record=dict(case_id=row['case_id'],terminal_state=t['state_after'],waiting_s=row['waiting_s'],
                    terminal_departure_options=int(count[0]),terminal_departure_max_margin=float(margin[0]),
                    interpretation='no forward departure in tested library' if not count[0] else 'departure available; investigate risk/progress')
        rows.append(record)
    save_json(out/'terminal_diagnosis.json',rows)
    for r in rows:print(json.dumps(r))


if __name__=='__main__':main()
