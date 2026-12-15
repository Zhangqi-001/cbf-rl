"""Conditional no-detection task corridors with fresh executable stop reserves.

The observation assumption only predicts task continuation. Online admission
must still recheck the current observed belief and an original full stop tail.
No target, presence bit, actual future observation or latency trace is read.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .information_progress import candidate_paths, scores
from .observation_branch_probe import interval_check
from .plan_retention import FinitePlan
from .terminal_extension_fast import route_copy
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction, propagated


def brake_reserve(view, state, controls):
    """Keep the actual current and proposed next input, then original braking."""
    c = view.cfg
    inputs = [np.asarray(u).copy() for u in controls]
    rate = np.array([c['a_rate'],c['k_rate']])*c['dt']
    for _ in range(view.safety.steps+1-len(inputs)):
        last = inputs[-1]
        inputs.append(np.clip([c['amin'],0.],
            np.maximum([c['amin'],-c['kmax']],last-rate),
            np.minimum([c['amax'],c['kmax']],last+rate)))
    inputs = np.asarray(inputs)
    path = prediction(state, inputs, c)
    view.safety.prepare(view.belief,view.map)
    margins = view.safety.adjusted(path[:,None],view.tick)[:,0]
    rest = bool(path[-1,3] == 0. and inputs[-1,0] <= 0.)
    valid = bool(np.isfinite(margins).all() and margins.min() >= -1e-6 and rest)
    return FinitePlan(view.tick,path,inputs,'absence_corridor','route_step','original_brake'),dict(
        valid=valid,full=float(margins.min()),static=float(margins[:,0].min()),
        immediate=float(margins[:9].min()),strict_rest=rest,
        checked_intervals=len(inputs),persistent_certified=False)


def route_task_paths(view, prefix, prefix_inputs, join, settings):
    """Three original constant-speed route laws after the committed join input."""
    c=view.cfg
    n=len(settings['route_speeds'])
    state=np.repeat(prefix[join,None],n,axis=0)
    previous=np.repeat(prefix_inputs[join,None],n,axis=0)
    paths=[state.copy()]
    inputs=[]
    rate=np.array([c['a_rate'],c['k_rate']])*c['dt']
    for k in range(settings['maximum_task_intervals']-join):
        if k == 0:
            u=previous.copy()
        else:
            point=view.navigator.waypoints[view.navigator.nearest(state[:,:2])]
            rel=point-state[:,:2]
            err=(np.arctan2(rel[:,1],rel[:,0])-state[:,2]+np.pi)%(2*np.pi)-np.pi
            desired=np.c_[1.8*(np.asarray(settings['route_speeds'])-state[:,3]),
                np.clip(2*np.sin(err)/np.maximum(.5,np.linalg.norm(rel,axis=1)),-c['kmax'],c['kmax'])]
            u=np.clip(desired,np.maximum([c['amin'],-c['kmax']],previous-rate),
                np.minimum([c['amax'],c['kmax']],previous+rate))
        state=move_batch(state,u,c['dt'],c['vmax'])
        paths.append(state.copy());inputs.append(u.copy());previous=u
    paths,inputs=np.asarray(paths),np.asarray(inputs)
    result=[]
    for j,speed in enumerate(settings['route_speeds']):
        p=np.concatenate([prefix[:join],paths[:,j]])
        u=np.concatenate([prefix_inputs[:join],inputs[:,j]])
        hits=np.flatnonzero(np.linalg.norm(p[:,:2]-view.navigator.goal,axis=1)<c['goal_radius'])
        if not len(hits):
            result.append(dict(speed=speed,reaches_goal=False,path=p,controls=u))
            continue
        end=int(hits[0]);p,u=p[:end+1],u[:end]
        result.append(dict(speed=speed,reaches_goal=True,path=p,controls=u))
    return result


def inspect_path(view,path,inputs,join,settings):
    """Reject on interval conflicts or absence of a fresh complete stop tail."""
    c=view.cfg
    # Conditional per-interval occupancy uses the original whole-speed padding.
    conditional=interval_check(view,path,'no_detection_each_boundary',join)
    minimum=float(conditional['margins'].min())
    row=dict(conditional_interval_margin=minimum,goal_intervals=len(inputs),
        no_detection_support_at_goal=len(conditional['final_active']),
        conditional_interval_pass=minimum>=-1e-6,
        reserve_checks=[],valid=False,persistent_certified=False,
        detection_branches_certified=False)
    if minimum < -1e-6:
        row.update(reason='conditional_interval_conflict',
            first_failed_interval=int(np.flatnonzero(conditional['margins'].min(1)<-1e-6)[0]))
        return row
    b=propagated(view.belief,view.tick)
    safety=route_copy(view)
    from types import SimpleNamespace
    for offset in range(len(path)-1):
        if offset >= join and offset+1 < len(inputs):
            current=inputs[offset]
            v=SimpleNamespace(cfg=c,safety=safety,belief=b,map=view.map,tick=b.tick)
            reserve,check=brake_reserve(v,path[offset],[current,inputs[offset+1]])
            row['reserve_checks'].append(dict(offset=offset,**check))
            if not check['valid']:
                row.update(reason='next_input_has_no_complete_stop_tail',
                    first_failed_reserve_offset=offset)
                return row
        b.transition(view.tick+offset+1)
        b.observe(path[offset+1,:2],None)
    row.update(valid=True,reason='conditional_goal_and_all_fresh_stop_reserves')
    return row


def root_subset(pack,utilities,settings):
    good=[int(i) for i in np.flatnonzero(pack['finite'])]
    if not good:return []
    selected=[]
    rules=[lambda i:-utilities[i]['score'],lambda i:-utilities[i]['progress_m'],
        lambda i:utilities[i]['heading_error_rad'],lambda i:-pack['full'][i]]
    for rule in rules:
        j=min(good,key=lambda i:(rule(i),i))
        if j not in selected:selected.append(j)
    # Add distinct source laws in decreasing information score, independent of
    # any modeled downstream outcome or actual target realization.
    for j in sorted(good,key=lambda i:(-utilities[i]['score'],i)):
        if len(selected)>=settings['maximum_root_candidates']:break
        if j not in selected and pack['names'][j] not in [pack['names'][i] for i in selected]:
            selected.append(j)
    return selected


def propose(view,information_settings,settings):
    assert not any(hasattr(view,k) for k in ('target','hidden_exists','truth_rng','truth_edge','script'))
    began=perf_counter()
    pack=candidate_paths(view,information_settings)
    utilities=scores(view,pack['path'],information_settings)
    selected=root_subset(pack,utilities,settings)
    rows=[];accepted=[];arrays={}
    for i in selected:
        join=pack['prefixes'][i]
        root=pack['path'][:,i]
        root_inputs=pack['controls'][:,i]
        candidates=route_task_paths(view,root,root_inputs,join,settings)
        result=dict(root_index=i,family=pack['names'][i],prefix_intervals=join,
            full_source_margin=float(pack['full'][i]),source_score=utilities[i],routes=[])
        for j,candidate in enumerate(candidates):
            if candidate['reaches_goal']:
                check=inspect_path(view,candidate['path'],candidate['controls'],join,settings)
            else:
                check=dict(valid=False,reason='route_did_not_reach_goal',
                    goal_intervals=None,reserve_checks=[])
            result['routes'].append(dict(speed=candidate['speed'],**check))
            arrays[f'root{i}_route{j}_path']=candidate['path']
            arrays[f'root{i}_route{j}_inputs']=candidate['controls']
            if check['valid']:
                accepted.append((check['goal_intervals'],-utilities[i]['score'],i,j,
                    candidate['path'],candidate['controls']))
        result['valid']=any(r['valid'] for r in result['routes'])
        rows.append(result)
    chosen=min(accepted,key=lambda q:q[:4]) if accepted else None
    descriptor=None
    if chosen is not None:
        ticks,_,i,j,path,controls=chosen
        descriptor=dict(source_tick=view.tick,root_index=i,route_index=j,
            root_family=pack['names'][i],prefix_intervals=pack['prefixes'][i],
            conditional_goal_intervals=ticks,
            full_source_root_plan=FinitePlan(view.tick,pack['path'][:,i].copy(),pack['controls'][:,i].copy(),
                'absence_corridor_root',pack['names'][i],'original_brake'),
            path=path,controls=controls)
    return descriptor,dict(source_tick=view.tick,root_candidates=len(pack['finite']),
        finite_root_candidates=int(pack['finite'].sum()),selected_roots=selected,rows=rows,
        proposed=chosen is not None,conditional_goals=len(accepted),
        selected_root=None if chosen is None else chosen[2],
        selected_route=None if chosen is None else chosen[3],
        measured_proposal_ms=1000*(perf_counter()-began),
        uses_hypothetical_no_detection=True,source_safety_does_not_prune_hypotheses=True,
        persistent_certified=False),arrays
