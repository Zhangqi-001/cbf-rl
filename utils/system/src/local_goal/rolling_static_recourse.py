"""Renew moving tubes while preserving a concrete known-static stopping tail."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .queue_viability_fast import rollout
from .path_braking_recourse import PrefixPlan
from src.stage3e.execution import prediction


def propose(view,reference,moving_speed_required=True,downside_priority=False,task_guide=None,
            motion_priority=False,reference_candidates=False,reference_ranking=False,
            handoff_preference=False,executable_handoff=False,guard_guided_choice=False):
    began=perf_counter();cfg=view.cfg;reference=np.asarray(reference)
    arc=np.r_[0.,np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1).cumsum()]
    closest=int(np.linalg.norm(reference[:,:2]-view.ego[:2],axis=1).argmin())
    aim=min(arc[closest]+1.2,arc[-1])
    point=np.array([np.interp(aim,arc,reference[:,0]),np.interp(aim,arc,reference[:,1])])
    vector=point-view.ego[:2]
    curve=float(np.clip(2*np.sin(np.arctan2(vector[1],vector[0])-view.ego[2])/
        max(np.linalg.norm(vector),.3),-cfg['kmax'],cfg['kmax']))
    speeds=np.unique([0.,.5,1.,1.5,2.,cfg['vmax']])
    curvatures=np.unique(np.r_[np.linspace(-cfg['kmax'],cfg['kmax'],9),curve])
    constant=np.asarray([(v,k) for v in speeds for k in curvatures])
    targets=np.repeat(constant[:,None],6,axis=1)
    curves=np.linspace(-cfg['kmax'],cfg['kmax'],5)
    turning=np.asarray([(v,k,l) for v in [.5,1.,1.5,2.] for k in curves for l in curves])
    extra=np.zeros((len(turning),6,2));extra[:,:,0]=turning[:,0,None]
    extra[:,0,1]=turning[:,1];extra[:,1,1]=turning[:,2]
    targets=np.concatenate([targets,extra])
    native=SimpleNamespace(cfg=cfg,ego=view.ego,current=view.current,
        safety=SimpleNamespace(steps=46,goal=view.safety.goal))
    states,controls=rollout(native,targets)
    desired_speed=np.r_[constant[:,0],turning[:,0]]
    families=['fixed_turn']*len(desired_speed)
    if reference_candidates:
        from .path_tracking_native import rollout as track
        pairs=[(v,l,b) for b in [-1,5,10,20] for v in [.5,1.,1.5,2.]
               for l in [.8,1.2,1.8]]
        tracked,inputs=track(native,reference,pairs)
        states=np.concatenate([states,tracked],axis=1)
        controls=np.concatenate([controls,inputs],axis=1)
        desired_speed=np.r_[desired_speed,[p[0] for p in pairs]]
        families+=['reference_tracking']*len(pairs)
    view.safety.prepare(view.belief,view.map)
    margins=view.safety.adjusted(states,view.tick)
    static_stop=np.isfinite(margins[:,:,0]).all(0)&(margins[:,:,0].min(0)>=-1e-6)
    reachable_stops = None
    if task_guide is not None:
        # A collision-free stopped tail can face a wall with no useful forward
        # continuation. The static heading guide is a task preference only;
        # it cannot relax or certify any dynamic occupancy constraint.
        reachable_stops = np.isfinite(task_guide.query(states[-1]))
        static_stop &= reachable_stops
    assert (states[-1,:,3]==0.).all() and (controls[-1,:,0]<=0.).all()
    target_speed=cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])
    plan=None;chosen=None;counts={};selection=None;hold_fallback=None
    for horizon in [25,15,10,5,2]:
        good=static_stop&np.isfinite(margins[:horizon+2]).all(axis=(0,2))&(
            margins[:horizon+2].min(axis=(0,2))>=-1e-6)
        endpoint=states[horizon+1]
        terminal=(np.linalg.norm(endpoint[:,:2]-view.safety.goal,axis=1)<=cfg['goal_radius'])&(
            endpoint[:,3]<=.25)
        moving=(desired_speed>target_speed)&(endpoint[:,3]>.1) if moving_speed_required else np.ones(len(desired_speed),bool)
        ids=np.flatnonzero(good&(moving|terminal));counts[str(horizon)]=len(ids)
        if not len(ids):continue
        if task_guide is not None:
            task=task_guide.query(endpoint)
            ids=ids[np.isfinite(task[ids])]
            counts[str(horizon)]=len(ids)
            if not len(ids):continue
        reference_task=None
        if task_guide is None or reference_ranking or handoff_preference:
            distance=np.linalg.norm(endpoint[:,None,:2]-reference[None,:,:2],axis=-1)
            angle=(endpoint[:,None,2]-reference[None,:,2]+np.pi)%(2*np.pi)-np.pi
            nearest=(distance+.25*(1-np.cos(angle))).argmin(-1)
            reference_task=arc[-1]-arc[nearest]+distance[np.arange(len(endpoint)),nearest]
            reference_task+=abs(angle[np.arange(len(endpoint)),nearest])/cfg['kmax']
            if task_guide is None or reference_ranking:
                task=reference_task
        if motion_priority:
            # A long stationary tube must not prevent trying a shorter lawful
            # moving tube. Keep the stopped option if no horizon can move.
            advances=np.linalg.norm(endpoint[:,:2]-view.ego[:2],axis=1)>.01
            moving_ids=ids[advances[ids]]
            if not len(moving_ids):
                if hold_fallback is None:
                    hold_fallback=(ids,task,horizon,reference_task)
                continue
            ids=moving_ids
        selection=(ids,task,horizon,reference_task)
        break
    if selection is None:
        selection=hold_fallback
    if selection is not None:
        ids,task,horizon,reference_task=selection
        tail_dynamic=margins[:,:,1].min(0)
        preferred=None;handoff_trials=[];joined_controls=None;joined_path=None
        if handoff_preference:
            from .static_task_witness import find_rejoin
            ordered=list(ids[np.argsort(reference_task[ids],kind='stable')][:2])
            if guard_guided_choice:
                ordered.insert(0,int(ids[np.argmin(task[ids])]))
            for candidate in dict.fromkeys(ordered):
                candidate=int(candidate)
                witness,detail=find_rejoin(view,states[horizon+1,candidate],
                    controls[horizon,candidate],reference)
                handoff_trials.append(dict(candidate=candidate,**detail))
                if witness is not None and executable_handoff:
                    ticks=witness['witness']['rejoin_tick']
                    combined=np.r_[controls[:horizon+1,candidate],witness['controls'][:ticks]]
                    exact=prediction(view.ego,combined,cfg)
                    static=view.safety.static_margin(exact[:,:2])-exact[:,3].max()*cfg['dt']/2
                    detail['composite_static_margin']=float(static.min())
                    if not np.isfinite(static).all() or static.min() < -1e-6:
                        continue
                    moving=view.safety.adjusted(exact[:27,None,:],view.tick)
                    detail['composite_current_dynamic_window_margin']=float(moving.min())
                    if not np.isfinite(moving).all() or moving.min() < -1e-6:
                        continue
                    assert (abs(np.diff(combined,axis=0))-
                        np.asarray([cfg['a_rate'],cfg['k_rate']])*cfg['dt']).max()<1e-8
                    joined_controls,joined_path=combined,exact
                if witness is not None:
                    preferred=candidate
                    break
        if preferred is not None:
            j=preferred
        elif downside_priority and horizon<=10:
            # When only a short tube survives, recover downstream clearance
            # before buying local path progress. This tail score is advisory;
            # the original exact short-tube admission remains mandatory.
            order=np.lexsort((task[ids],-tail_dynamic[ids]))
            j=int(ids[order[0]])
        else:
            j=int(ids[np.argmin(task[ids])])
        if joined_controls is not None:
            from .observed_return_contract import ObservedReferencePlan
            plan=ObservedReferencePlan(view.tick,joined_path,joined_controls,
                'observed_reference_return',f'candidate{j}_h{horizon}')
            plan.static_handoff_detail=handoff_trials[-1]
        else:
            exact=prediction(view.ego,controls[:horizon+1,j],cfg)
            assert float(abs(exact-states[:horizon+2,j]).max())<1e-8
            plan=PrefixPlan(view.tick,exact,controls[:horizon+1,j],
                'rolling_static_stop_tube',f'candidate{j}_h{horizon}')
        check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
        assert check['valid']
        chosen=dict(index=j,horizon=horizon,desired_speed=float(desired_speed[j]),
            family=families[j],
            static_reference_handoff_found=preferred is not None,
            reference_return_commands_included=joined_controls is not None,
            guided_choice_guarded=guard_guided_choice,
            actual_execution_intervals=len(plan.controls)-1,
            handoff_preference_trials=handoff_trials,
            task=float(task[j]),static=float(margins[:horizon+2,j,0].min()),
            dynamic=float(margins[:horizon+2,j,1].min()),
            stopped_tail_dynamic_margin=float(tail_dynamic[j]),
            downstream_clearance_priority=bool(downside_priority and horizon<=10),
            static_stopped_tail_margin=float(margins[:,j,0].min()))
    return plan,dict(candidates=len(desired_speed),valid_by_horizon=counts,selected=chosen,
        moving_speed_required=moving_speed_required,
        downside_priority=downside_priority,
        advisory_task_guide_used=task_guide is not None,
        motion_priority=motion_priority,
        reference_candidates=reference_candidates,
        reference_ranking=reference_ranking,
        stopped_fallback_used=motion_priority and selection is hold_fallback and selection is not None,
        advisory_goal_reachable_stops=None if reachable_stops is None else int(reachable_stops.sum()),
        static_stopped_tails=int(static_stop.sum()),
        compute_ms=1000*(perf_counter()-began),hidden_truth_used=False,persistent_certified=False,
        scope='Dynamic current-belief moving prefix with a known-static stopped remainder. '
            'The stopped remainder is not a dynamic safety certificate.')


def flexible(view,reference):
    return propose(view,reference,moving_speed_required=False)
