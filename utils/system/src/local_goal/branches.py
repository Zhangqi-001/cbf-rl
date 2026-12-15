"""Paired multi-step interventions with full, unchanged closed-loop outcomes.

Snapshots contain evaluator truth to simulate offline labels. Only 96 lawful
features and maneuver descriptors leave the evaluator and enter learning.
"""
import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from .common import ROOT, CONFIG, read, save, setup, load_base, features, csv_write
from .env import LocalEnv
from src.stage4b.evaluate import script_for


def maneuver_library():
    # Interior acceleration/steering perturbations complement the extreme
    # actions; each is held for a declared physical window.
    return [(0.,0.,0)]+[(v,k,h) for h,values in [
        (5,[(.10,0.),(-.12,0.),(0.,.16),(0.,-.16),(.10,.14)]),
        (12,[(.18,0.),(-.22,0.),(0.,.32),(0.,-.32),(.12,.22)])]
        for v,k in values]


class Controller:
    def __init__(self, model):
        self.model=model;self.env=None;self.packet=None;self.x=None
        self.offset=np.zeros(2);self.until=-1;self.origins=[]

    def __call__(self, p, planner):
        self.packet=p;self.x=features(self.env,p)
        action=self.model.predict(self.x[:72],deterministic=True)[0]
        if p['tick'] < self.until:
            action=np.clip(action+self.offset,-1,1)
            self.origins.append(int(p['tick']))
        return action


def clone(env, controller):
    # Immutable geometry/model and empirical clocks are shared, mutable safety,
    # belief, request queues and evaluator RNG states are copied independently.
    shared=[controller.model,env.cfg,env.map,env.graph,env.navigator,env.delay_script]
    return copy.deepcopy(env,{id(z):z for z in shared})


def outcome(env, controller, start_tick, descriptor, audit_contact=False):
    c=env.cfg;v,k,h=descriptor
    controller.offset=np.array([v,k]);controller.until=start_tick+h;controller.origins=[]
    rows=[];reward=0.;contacts=False;success=False;tv=0.;distance=0.;intervention=0.;noback=0;applied=0
    while True:
        _,r,term,trunc,info=env.transition();row=env.last_record
        rows.append(row);reward+=r;contacts |= info['collision'];success |= info['goal']
        tv+=info['tv'];intervention+=info['intervention']**2*c['dt'];noback+=info['no_valid_backup']
        distance+=float(np.linalg.norm(np.asarray(row['state_after'])[:2]-row['state'][:2]))
        meta=row['applied_meta'];applied+=int(meta.get('source')=='planner' and meta.get('origin_tick') in controller.origins)
        if term or trunc:break
    finite=[bool(z['timing']['selected_finite']) for z in rows]
    prefix=[bool(z['timing']['selected_immediate']) for z in rows[:min(8,len(rows))]]
    geometry={}
    if audit_contact:
        from .branch_contact import classify
        geometry=classify(env,rows)
        geometry['terminal_actuation_segments']=rows[-1]['actuation_segments']
    return dict(success=bool(success),contact=bool(geometry.get('geometric_contact',contacts)),
        collision_flag=bool(contacts),contact_label_semantics='geometric_dense_audit' if audit_contact else 'conservative_collision_flag',
        timeout=bool(rows[-1]['timeout']),**geometry,
        prefix_feasibility=bool(all(prefix)),window_feasibility=bool(all(finite[:48])),
        continuation_feasibility=bool(all(finite[6:54])) if len(finite)>6 else bool(success),
        physical_steps=len(rows),reward=reward,waiting_s=sum(z['state_after'][3]<.1 for z in rows)*c['dt'],
        no_backup_steps=int(noback),distance=distance,tv=tv,intervention_energy=intervention,
        finish_tick=env.tick,actual_applications=applied,
        task_value=float(success)-float(contacts)-.10*float(rows[-1]['timeout'])-.001*len(rows),
        terminal_state=env.ego.tolist(),
        first_input=rows[0]['physical_input'],first_state_after=rows[0]['state_after'])


def case_branches(case, probe_ticks, profile, folder, exact_cache=False, audit_contact=False):
    setup();import torch
    torch.set_num_threads(1)
    if exact_cache:
        from .exact_cache import install
        install()
    cfg=read(CONFIG);model=load_base();control=Controller(model)
    script,_=script_for(cfg,case,profile)
    env=LocalEnv(cfg,'frozen_sac',control,script=script);control.env=env
    env.reset(options={'case_seed':case['seed'],**({'dynamic_seed':case['dynamic_seed']} if 'dynamic_seed' in case else {})})
    results=[];began=time.perf_counter();library=maneuver_library();completed=[]
    try:
        while True:
            tick=env.tick
            snapshot=clone(env,control) if tick in probe_ticks else None
            _,_,term,trunc,info=env.transition()
            if snapshot is not None and info['timing']['planner_launched']:
                xx=control.x.copy();group=[]
                for index,descriptor in enumerate(library):
                    b=clone(snapshot,snapshot.callback)
                    b.callback.env=b
                    assert b.planner.owner is b and b.planner.callback is b.callback
                    result=outcome(b,b.callback,tick,descriptor,audit_contact)
                    result.update(case_id=case['id'],case_seed=case['seed'],map_group=case['seed']//2,
                        dynamic_seed=case.get('dynamic_seed'),profile=profile,probe_tick=tick,candidate=index,
                        descriptor=list(descriptor),x=xx.tolist(),offline_truth_labels_only=True)
                    group.append(result);b.close()
                # No-op branch must match the unbranched next physical transition.
                baseline=group[0]
                err=max(float(np.max(abs(np.asarray(baseline['first_state_after'])-env.ego))),
                    float(np.max(abs(np.asarray(baseline['first_input'])-env.last_record['physical_input']))))
                assert err < 1e-10,err
                for result in group:result['first_step_baseline_error']=err
                results+=group;completed.append(tick)
                output=Path(folder)/f'{case["id"]}_{profile}_{tick:03d}.json'
                if output.exists():assert read(output)==group
                else:save(output,group)
            if term or trunc:break
        return dict(case_id=case['id'],states=len(completed),branches=len(results),probe_ticks=completed,
            wall_s=time.perf_counter()-began,contact_differences=sum(z['contact']!=results[i//len(library)*len(library)]['contact'] for i,z in enumerate(results)),
            success_differences=sum(z['success']!=results[i//len(library)*len(library)]['success'] for i,z in enumerate(results)))
    finally:
        env.close()
        if exact_cache:
            from .exact_cache import uninstall
            uninstall()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['key','training'],default='key')
    parser.add_argument('--cases',type=int,default=48);parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--output');parser.add_argument('--exact-cache',action='store_true');args=parser.parse_args();setup();cfg=read(CONFIG)
    out=Path(args.output) if args.output else ROOT/'branches'/args.split
    out.mkdir(parents=True,exist_ok=True)
    if args.split=='key':
        cases=[c for c in cfg['development_cases'] if c.get('layout') in [511,620,810005,810011] and c['seed']%2]
        ticks=[10,30,60,100,150];profiles=['trace_frozen']
    else:
        layouts=cfg['branch_data_maps'][:args.cases]
        cases=[dict(id=f'train_{m}',seed=2*m+int(m%3!=0),dynamic_seed=m*13+1) for m in layouts]
        ticks=[10,50,100];profiles=['trace_frozen','trace_intervention']
    tasks=[(c,ticks,profiles[i%len(profiles)],str(out),args.exact_cache) for i,c in enumerate(cases)]
    save(out/'definition.json',dict(split=args.split,cases=cases,probe_ticks=ticks,
        library=maneuver_library(),exact_cache=args.exact_cache,no_independent_test=True,
        labels='complete later navigation with unchanged lawful frozen policy; no online oracle'))
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(case_branches,*t) for t in tasks]):
            result=f.result();results.append(result);print(json.dumps(result),flush=True)
            save(out/'status.json',dict(completed_cases=len(results),expected_cases=len(tasks),results=results))
    save(out/'completed.json',dict(cases=len(results),states=sum(r['states'] for r in results),
        branches=sum(r['branches'] for r in results),results=results))


if __name__=='__main__':main()
