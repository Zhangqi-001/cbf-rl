"""Replay stalled development histories and inspect executable motion choices."""
from pathlib import Path
from collections import Counter

import numpy as np

from .common import read,save,csv_write,setup
from .exact_cache import install
from .plan_retention import RetainedPlanEnv
from .route_option_analysis import raw_trace
from .window_chain import initialize,bank,composed,NAMES
from src.stage3e.execution import prediction
from src.stage2.safety import SCALE
from src.stage4b.evaluate import script_for


def probe(env,tick,parameters,saved):
    state=env.ego.copy()
    current=env.scheduled['control'].copy() if env.scheduled is not None else env.current.copy()
    initialize(env.safety,state,env.belief,parameters)
    lead=prediction(state,[current],env.cfg)[-1]
    p,u=bank(env.safety,lead[None],current[None])
    p,u=p[:,0],u[:,0]
    h=parameters['moving_prefix_ticks']
    pack=composed(env.safety,state,current,env.belief,p[:h+1],u[:h])
    distance=float(env.navigator.distance(lead[:2])[0])
    cost=env.navigator.distance(p[12,:,:2])+.15*np.linalg.norm((u[0]-current)/SCALE,axis=1)
    choices=[]
    for a,name in enumerate(NAMES):
        good=np.flatnonzero(pack['finite'][a])
        suffix=None
        if len(good):
            suffix_cost=env.navigator.distance(pack['path'][12,a,:,:2])-.01*pack['full'][a]
            suffix=int(good[np.argmin(suffix_cost[good])])
        entry=dict(name=name,eligible_suffixes=len(good),cost=float(cost[a]),
            first_control=u[0,a].tolist(),prefix_end=p[h,a].tolist(),
            prefix_distance_progress=distance-float(env.navigator.distance(p[h,a,:2])[0]),
            prefix_displacement=float(np.linalg.norm(p[h,a,:2]-lead[:2])),
            prefix_travel=float(np.linalg.norm(np.diff(p[:h+1,a,:2],axis=0),axis=1).sum()),
            suffix=NAMES[suffix] if suffix is not None else None)
        if suffix is not None:
            terminal=pack['path'][-1,a,suffix]
            entry.update(terminal_state=terminal.tolist(),
                terminal_distance_progress=distance-float(env.navigator.distance(terminal[:2])[0]),
                margin=float(pack['full'][a,suffix]))
        choices.append(entry)
    eligible=[r for r in choices if r['eligible_suffixes']]
    moving=[r for r in eligible if r['prefix_travel']>.1]
    selected=min(eligible,key=lambda r:r['cost']) if eligible else None
    pending=env.pending
    planner={}
    if pending is not None and pending['apply_tick']==tick+1:
        planner=dict(prefix_travel=float(np.linalg.norm(np.diff(pending['path'][:h+1,:2],axis=0),axis=1).sum()),
            prefix_distance_progress=distance-float(env.navigator.distance(pending['path'][h,:2])[0]),
            first_control=pending['control'].tolist(),request=pending['request'].tolist())
    return dict(tick=tick,state=state.tolist(),detected_ever=env.belief.detected_ever,
        support_edges=len(env.belief.active),legal_prefixes=len(eligible),moving_legal_prefixes=len(moving),
        selected_feedback=selected['name'] if selected else None,choices=choices,planner=planner,
        actual_planner_accepted=saved['timing']['planner_accepted'],
        actual_next_input=saved['timing']['scheduled_action'],
        actual_scope=saved['timing']['continuation_scope'])


def main():
    setup(False)
    install()
    cfg=read('configs/local_goal_v1.json')
    declaration=read('configs/local_plan_retention_20261108.json')
    out=Path('results/local_task_recourse_20261108/diagnosis_v1')
    out.mkdir(parents=True,exist_ok=False)
    jobs=[('key_v1','new4a_810011_1','trace_frozen',[28,60,150,300]),
          ('key_v1','new4a_810005_1','trace_frozen',[28,60,150,300]),
          ('fresh_v1','chain_22290000_0','trace_frozen',[30,60,150,300]),
          ('fresh_v1','chain_22290002_0','trace_frozen',[30,60,150,300]),
          ('fresh_v1','chain_22290007_1','trace_intervention',[37,60,150,300])]
    entries=[]
    runs=[]
    for run,name,profile,ticks in jobs:
        case=next(c for c in declaration['key_cases']+declaration['fresh_cases'] if c['id']==name)
        row=read(Path('results/local_plan_retention_20261108')/run/'retain_on_empty'/profile/'rows'/f'{name}_frozen_sac.json')
        reference=raw_trace(row)
        script,_=script_for(cfg,case,profile)
        env=None
        def callback(packet,planner):
            return np.array(reference[packet['tick']]['timing']['proposal_request'])
        RetainedPlanEnv.parameters=declaration['parameters']
        env=RetainedPlanEnv(cfg,'frozen_sac',callback,script=script)
        options=dict(case_seed=case['seed'])
        if 'dynamic_seed' in case: options['dynamic_seed']=case['dynamic_seed']
        env.reset(options=options)
        error=0.
        try:
            while env.tick<=max(ticks):
                tick=env.tick
                if tick in ticks:
                    entries.append(dict(case_id=name,profile=profile,
                        **probe(env,tick,declaration['parameters'],reference[tick])))
                env.transition()
                for field in ['state','state_after','physical_input']:
                    error=max(error,float(np.max(abs(np.array(env.last_record[field])-reference[tick][field]))))
                assert error<1e-10,(name,tick,error)
            runs.append(dict(case_id=name,profile=profile,physical_intervals=env.tick,replay_error=error))
            save(out/'states.json',entries)
            save(out/'runs.json',runs)
            print(dict(case=name,probes=[(r['tick'],r['legal_prefixes'],r['moving_legal_prefixes'],r['selected_feedback'])
                for r in entries if r['case_id']==name],replayed_intervals=env.tick),flush=True)
        finally:
            env.close()
    save(out/'completed.json',dict(replayed_histories=len(runs),physical_intervals=sum(r['physical_intervals'] for r in runs),
        probes=len(entries),maximum_replay_error=max(r['replay_error'] for r in runs),
        new_closed_loop_evaluation_episodes=0,policy_updates=0,online_hidden_truth_used=False))


if __name__=='__main__':
    main()
