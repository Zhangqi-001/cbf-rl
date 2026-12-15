"""Conservative, all-future stationary terminal-set coverage on saved traces.

The grid bound certifies emptiness only for the existing circumscribed-footprint
terminal criterion. It does not prove that every possible moving controller is
unsafe, and it never supplies true target motion to online control.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import gzip
import json
import numpy as np
from .common import ROOT, CONFIG, read, save, setup, csv_write
from .env import LocalEnv
from src.stage3c.occupancy import AbsoluteOccupancy


def analyze(folder, output, spacing=.2):
    setup(); cfg=read(CONFIG); rows=[]
    for trace in sorted(Path(folder).glob('*/traces/*_frozen_sac.jsonl.gz')):
        with gzip.open(trace,'rt',encoding='utf-8') as stream: records=[json.loads(line) for line in stream]
        case_seed=records[0]['case_seed']
        env=LocalEnv(cfg,'frozen_sac',lambda *args:np.zeros(2))
        try:
            env.reset(options={'case_seed':case_seed})
            radius=.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])
            # Include both endpoints; every point in the rectangular world is
            # within spacing/sqrt(2) of at least one lattice point.
            xx,yy=np.meshgrid(np.arange(0,cfg['world'][0]+spacing/2,spacing),
                              np.arange(0,cfg['world'][1]+spacing/2,spacing))
            points=np.c_[xx.ravel(),yy.ravel()]; cover=spacing/np.sqrt(2)
            clearance=env.map.clearance(points)
            exact=clearance>=radius+cfg['safety_margin']
            cover_candidates=clearance>=radius+cfg['safety_margin']-cover
            occupancy=AbsoluteOccupancy(env.graph,cfg)
            indices=sorted(set([0,min(10,len(records)-1),len(records)-1]+
                [i for i in range(1,len(records)) if records[i]['detected_ever']!=records[i-1]['detected_ever']]))
            for index in indices:
                record=records[index]
                # Support is the legally updated observation at the end of the
                # saved physical interval, so its absolute tick is index+1.
                belief=SimpleNamespace(tick=index+1,active=np.asarray(record['active_support_edges'],int))
                occupancy.update(belief)
                dynamic,count=occupancy.terminal_dynamic_margin(points,
                    radius+cfg['target_radius']+cfg['initial_cell_radius']+cfg['safety_margin'])
                feasible=exact & (dynamic>=0)
                upper=float(dynamic[cover_candidates].max()+cover) if cover_candidates.any() else None
                rows.append(dict(case_seed=case_seed,trace=trace.as_posix(),tick=index+1,
                    legally_detected=record['detected_ever'],active_edges=len(belief.active),
                    eventually_reachable_edges=count,grid_spacing=spacing,cover_radius=cover,
                    static_feasible_grid_points=int(exact.sum()),
                    stationary_terminal_grid_points=int(feasible.sum()),
                    terminal_criterion_global_upper_bound=upper,
                    criterion_empty_proven=upper is not None and upper<0,
                    empty_support=len(belief.active)==0,
                    dynamic_persistent_certificate_supplied=False,
                    scope='all-future stationary terminal criterion only; moving recovery not ruled out'))
        finally: env.close()
    assert rows
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    csv_write(output/'terminal_domain.csv',rows)
    save(output/'analysis.json',dict(records=len(rows),empty_criterion_proofs=sum(r['criterion_empty_proven'] for r in rows),
        empty_support_records=sum(r['empty_support'] for r in rows),
        current_executor_persistent_certified_steps=0,
        claim='Finite-window execution has not implemented a dynamic persistent certificate',rows=rows))
    print(dict(records=len(rows),empty_criterion_proofs=sum(r['criterion_empty_proven'] for r in rows)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();analyze(args.input,args.output)
