"""Observed endpoint context, reconstructed exclusively from its causal prefix.

These are diagnostic source+20 inputs, not information available at source.
Unreceived planner results, evaluator target positions and outcomes are excluded.
"""
import numpy as np


def received_plan_features(path,controls,start_tick,cut_tick,ego,goal,cfg):
    if path is None:return np.zeros(23,np.float32)
    path=np.asarray(path);controls=np.asarray(controls);offset=cut_tick-start_tick
    if offset<0 or offset>=len(controls):return np.zeros(23,np.float32)
    remainder=path[offset:];c,s=np.cos(ego[2]),np.sin(ego[2]);values=[1.,len(controls[offset:])/100.,min(offset,100)/100.]
    for step in [1,5,10,len(remainder)-1]:
        state=remainder[min(step,len(remainder)-1)];delta=state[:2]-ego[:2];angle=state[2]-ego[2]
        values.extend([(c*delta[0]+s*delta[1])/10,(-s*delta[0]+c*delta[1])/10,np.cos(angle),np.sin(angle),state[3]/cfg['vmax']])
    return np.asarray(values,np.float32)


def context_features(records,graph,goal,cfg):
    assert records
    last=records[-1];cut_tick=round(last['t']/cfg['dt'])+1;ego=np.asarray(last['state_after'])
    assert all(r['t'] < cut_tick*cfg['dt']-1e-8 for r in records)
    active=np.asarray(last['active_support_edges'],int);ids=active.copy();period=cfg['target_period_steps']
    dynamic=[];last_switch=0
    for tau in [0.,1.,2.,4.]:
        absolute=cut_tick+tau/cfg['dt'];switches=int(np.floor((absolute+1e-8)/period))-cut_tick//period
        for _ in range(switches-last_switch):ids=graph.turn_successors(ids,np.deg2rad(cfg['target_max_turn_deg']))
        last_switch=switches;phase=(absolute%period)/period
        points=graph.positions(ids,phase);risk=np.zeros(12)
        if len(points):
            delta=points-ego[:2];distance=np.linalg.norm(delta,axis=-1)
            angle=(np.arctan2(delta[:,1],delta[:,0])-ego[2]+np.pi)%(2*np.pi)
            sectors=np.minimum(11,(angle/(2*np.pi)*12).astype(int))
            np.maximum.at(risk,sectors,np.clip(1-distance/cfg['sensor_range'],0,1))
            nearest=min(float(distance.min())/cfg['sensor_range'],1.)
        else:nearest=1.
        dynamic.extend([*risk,nearest])
    past=records[-10:];timings=[r['timing'] for r in past]
    history=[np.mean([t.get(k,False) for t in timings]) for k in
        ['selected_finite','selected_immediate','executor_deadline_miss','planner_launched','planner_accepted','feedback_takeover']]
    history.extend([np.mean([t.get('flow_commitment',{}).get('used',False) for t in timings]),
        np.mean([t.get('mobile_admission',{}).get('used',False) for t in timings]),
        np.mean([r['detected_ever'] for r in past]),np.mean([r['state_after'][3]/cfg['vmax'] for r in past]),
        np.mean([r['state_after'][3]<.05 for r in past]),
        np.linalg.norm(np.diff(np.array([r['physical_input'] for r in past])/[3.5,1.3],axis=0),axis=1).sum()/10])
    timing=last['timing'];flow=timing.get('flow_commitment',{});margins=timing.get('selected_margins',{})
    def age(meta):
        tick=(meta or {}).get('origin_tick');return 0. if tick is None else np.clip(cut_tick-tick,0,100)/100.
    memory=[age(last.get('applied_meta')),age(timing.get('scheduled_meta')),
        *[np.clip(margins.get(k,0.),-10,10)/10 for k in ['static','full','immediate']],
        float(flow.get('admitted_once',False)),max(0,flow.get('remaining_intervals',0)-1)/100,
        float(timing.get('mobile_admission',{}).get('used',False)),float(timing.get('continuous_prefix',{}).get('used',False))]
    # A result is admitted only by a recorded acceptance, never by its mere presence.
    received=None;flow_plan=None;accepted_origins=[];available={round(r['t']/cfg['dt']):r for r in records}
    for row in records:
        t=row['timing'];origin=t.get('accepted_request_origin_tick')
        if t.get('planner_accepted') and origin is not None and origin in available:
            proposal=available[origin]['timing'];end=proposal.get('planner_end_s',float('inf'))
            if end <= row['t']+cfg['dt']+1e-8 and 'planner_return_path' in proposal:
                received=(proposal['planner_return_path'],proposal['planner_return_controls'],round(proposal['planner_application_s']/cfg['dt']))
                accepted_origins.append(origin)
        f=t.get('flow_commitment',{})
        if 'admitted_path' in f:
            flow_plan=(f['admitted_path'],f['admitted_inputs'],f['admitted_source_tick'])
        if f.get('release_reason'):flow_plan=None
    if not flow.get('used',False):flow_plan=None
    # A superseded planner path is not represented as the currently retained plan.
    meta=timing.get('scheduled_meta') or {}
    if meta.get('source')!='planner' or meta.get('origin_tick') not in accepted_origins:received=None
    def plan(value):return received_plan_features(*(value or (None,None,0)),cut_tick,ego,goal,cfg)
    output=np.r_[dynamic,history,memory,plan(received),plan(flow_plan)].astype(np.float32)
    assert output.shape==(119,) and np.isfinite(output).all()
    return output,dict(cut_tick=cut_tick,accepted_origins=accepted_origins,
        received_planner_present=bool(received is not None),received_flow_present=bool(flow_plan is not None),
        pending_result_used=False,evaluator_target_used=False)
