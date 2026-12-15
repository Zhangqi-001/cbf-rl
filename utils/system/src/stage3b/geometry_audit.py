"""Original geometric contact criterion with curvature-aware numeric diagnostics."""
import json
import numpy as np
from src.stage2b.motion import move_batch,rectangle_circle_gaps,static_separation_lower
from src.unstructured_v1.geometry import Map
from .numeric import state_error,roundoff_tolerance


def contact_audit(run,row,tr,cfg):
    states=np.array([t['state'] for t in tr]);after=np.array([t['state_after'] for t in tr]);actions=np.array([t['action'] for t in tr])
    errors=state_error(move_batch(states,actions,cfg['dt'],cfg['vmax']),after);tolerance=roundoff_tolerance(actions[:,1])
    assert np.all(errors<=tolerance),(float(errors.max()),float(tolerance.max()))
    contact=False;minimum=None;dynamic_clear=True;first=None
    if row['hidden_exists']:
        ends=np.array([t['target_evaluator'] for t in tr]);starts=np.array([t['target_before_evaluator'] for t in tr])
        f=np.linspace(0,1,101);dense=move_batch(states[:,None,:],actions[:,None,:],cfg['dt']*f[None,:],cfg['vmax'])
        target=starts[:,None,:]+f[None,:,None]*(ends-starts)[:,None,:]
        gaps=rectangle_circle_gaps(dense,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
        minimum=float(gaps.min());contact=minimum<=0;hits=np.argwhere(gaps<=0)
        if len(hits):first=float((hits[0,0]+f[hits[0,1]])*cfg['dt'])
        speed=np.maximum(states[:,3],after[:,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*np.abs(actions[:,1]))
        vt=np.linalg.norm(ends-starts,axis=1)/cfg['dt'];bound=float(np.max(speed+vt)*cfg['dt']/200)
        dynamic_clear=minimum>bound
    static_contact=False;static_clear=True
    if row['collision']:
        polygons=json.loads((run/'events'/f'{row["case_id"]}_{row["method"]}.json').read_text())['polygons'];map_=Map(polygons,cfg['world'])
        f=np.linspace(0,1,1001);dense=move_batch(states[-1][None,:],actions[-1][None,:],cfg['dt']*f,cfg['vmax'])
        sg=np.array([static_separation_lower(map_,x,cfg['vehicle_length'],cfg['vehicle_width']) for x in dense])
        static_contact=bool(sg.min()<=0);v=max(states[-1,3],after[-1,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*abs(actions[-1,1]))
        static_clear=sg.min()>v*cfg['dt']/2000
        if row['hidden_exists'] and not contact:
            target=starts[-1]+f[:,None]*(ends[-1]-starts[-1]);dg=rectangle_circle_gaps(dense,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
            minimum=min(minimum,float(dg.min()));contact=bool(dg.min()<=0)
            dynamic_clear=(np.min(gaps[:-1])>bound if len(gaps)>1 else True) and dg.min()>(v+vt[-1])*cfg['dt']/2000
    assert not ((contact or static_contact) and not row['collision'])
    kind='geometric_contact' if contact or static_contact else 'conservative_flag_only' if row['collision'] and dynamic_clear and static_clear else 'unresolved_flag' if row['collision'] else 'no_flag'
    return dict(geometric_contact=contact or static_contact,collision_class=kind,dense_min_dynamic_gap=minimum,
        first_dynamic_contact_s=first,dynamics_error=float(errors.max()),numeric_tolerance_exceedances=int((errors>tolerance).sum()),
        fixed_1e7_diagnostic_exceedances=int((errors>1e-7).sum()))
