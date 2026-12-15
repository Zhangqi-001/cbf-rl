"""Additional training-only geometry and paired latent-motion realizations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from .common import ROOT,CONFIG,read,save,setup,sha
from .branches import case_branches,maneuver_library


def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',type=int,default=16)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--output',required=True)
    p.add_argument('--offset',type=int,default=0);p.add_argument('--exact-cache',action='store_true')
    p.add_argument('--probe-ticks',type=int,nargs='+',default=[0,10,50])
    p.add_argument('--audit-contact',action='store_true')
    args=p.parse_args();setup();cfg=read(CONFIG)
    eligible=[m for m in cfg['geometry_branch_data_maps'] if m%3!=0]
    maps=eligible[args.offset:args.offset+args.maps]
    assert len(maps)==args.maps
    # Both realizations from a map belong to the same validation fold. The
    # dynamic seed is evaluator-only; it is never included in network features.
    cases=[dict(id=f'train_geo_{m}_{j}',seed=2*m+1,dynamic_seed=m*13+j,
                map_group=m) for m in maps for j in [1,2]]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    definition=dict(cases=cases,probe_ticks=args.probe_ticks,profiles=['trace_frozen','trace_intervention'],
        library=maneuver_library(),independent_test_loaded=False,
        exact_cache=args.exact_cache,audit_contact=args.audit_contact,offset=args.offset,same_map_realizations_nested=True,source_sha256={str(p):sha(p) for p in
            [Path('src/local_goal/branches.py'),Path(__file__),Path('src/local_goal/scenes.py')]})
    if (out/'definition.json').exists():assert read(out/'definition.json')==definition
    else:save(out/'definition.json',definition)
    status=read(out/'status.json') if (out/'status.json').exists() else dict(completed_cases=0,expected_cases=len(cases),results=[])
    assert status['expected_cases']==len(cases)
    results=list(status['results']);done={z['case_id'] for z in results}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[(c,args.probe_ticks,['trace_frozen','trace_intervention'][i%2],str(out),args.exact_cache,args.audit_contact)
               for i,c in enumerate(cases) if c['id'] not in done]
        for future in as_completed([pool.submit(case_branches,*t) for t in tasks]):
            row=future.result();results.append(row);print(json.dumps(row),flush=True)
            save(out/'status.json',dict(completed_cases=len(results),expected_cases=len(cases),results=results))
    save(out/'completed.json',dict(cases=len(results),states=sum(z['states'] for z in results),
        branches=sum(z['branches'] for z in results),results=results))


if __name__=='__main__':main()
