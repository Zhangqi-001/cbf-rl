"""Offline geometry classification of a branch's unchanged terminating flag."""
import numpy as np
from src.stage2b.motion import move_batch, rectangle_circle_gaps, static_separation_lower


def static_separation_batch(map_, states, length, width):
    """The identical polygon/world separating-axis bound, evaluated in batches."""
    states=np.asarray(states);p=states[:,:2];th=states[:,2]
    e=np.stack([np.cos(th),np.sin(th)],1);f=np.stack([-e[:,1],e[:,0]],1)
    hl,hw=length/2,width/2
    extent=hl*np.abs(e)+hw*np.abs(f)
    result=np.concatenate([p-extent,map_.world-p-extent],1).min(1)
    for poly,(axes,lo,hi) in zip(map_.polygons,map_.axes):
        projection=p@axes.T;rr=hl*np.abs(e@axes.T)+hw*np.abs(f@axes.T)
        gap=np.maximum(lo-projection-rr,projection-rr-hi)
        le=e@poly.T-(p*e).sum(1,keepdims=True)
        lf=f@poly.T-(p*f).sum(1,keepdims=True)
        boxgap=np.stack([le.min(1)-hl,lf.min(1)-hw,-hl-le.max(1),-hw-lf.max(1)],1)
        result=np.minimum(result,np.concatenate([gap,boxgap],1).max(1))
    return result


def classify(env, rows):
    flagged=bool(rows[-1]['collision']);cfg=env.cfg
    if not flagged:
        return dict(geometric_contact=False,collision_class='no_flag',
                    minimum_terminal_dynamic_gap=None,minimum_terminal_static_gap=None)
    dynamic_min=None;dynamic_clear=True;static_min=float('inf');static_clear=True
    # The unchanged simulation stops at the first conservative interval flag.
    # Audit every 20-ms segment in that complete final 100-ms interval, using
    # the same dense geometry and Lipschitz clearance bound as finish_row.
    for segment in rows[-1]['actuation_segments']:
        x=np.asarray(segment['state']);u=np.asarray(segment['action'])
        fractions=np.linspace(0,1,1001)
        states=move_batch(x,u,cfg['sub_dt']*fractions,cfg['vmax'])
        static=static_separation_batch(env.map,states,cfg['vehicle_length'],cfg['vehicle_width'])
        speed=max(x[3],states[-1,3])*(1+env.safety.radius*abs(u[1]))
        bound=speed*cfg['sub_dt']/2000
        static_min=min(static_min,float(static.min()));static_clear &= bool(static.min()>bound)
        if env.hidden_exists:
            before=np.asarray(segment['target_before_evaluator']);after=np.asarray(segment['target_evaluator'])
            targets=before+fractions[:,None]*(after-before)
            gaps=rectangle_circle_gaps(states,targets,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
            gap=float(gaps.min());dynamic_min=gap if dynamic_min is None else min(dynamic_min,gap)
            vt=float(np.linalg.norm(after-before))/cfg['sub_dt']
            dynamic_clear &= bool(gap>(speed+vt)*cfg['sub_dt']/2000)
    contact=bool(static_min<=0 or (dynamic_min is not None and dynamic_min<=0))
    kind='geometric_contact' if contact else 'conservative_flag_only' if static_clear and dynamic_clear else 'unresolved_flag'
    return dict(geometric_contact=contact,collision_class=kind,
                minimum_terminal_dynamic_gap=dynamic_min,minimum_terminal_static_gap=static_min)
