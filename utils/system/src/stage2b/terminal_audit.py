"""Explain terminal stalls with legal support, without changing any rollout."""
import json
import sys
from pathlib import Path
import numpy as np
from src.stage2.analyze import read_trace
from src.stage2.experiment import DiagnosticEnv,normalized,save_json
from src.stage2.navigation import RouteFollower
from .safety import DynamicRecoveryFilter
from .oracle import RecordedActions
from .deadlock import departure_reserve


def main():
    root=Path(sys.argv[1]);out=root/'terminal_support_audit';out.mkdir(exist_ok=False)
    run=root/'main_v0';cfg=json.loads((run/'config.json').read_text());records=[]
    for p in sorted((run/'rows').glob('*dynamic*.json')):
        row=json.loads(p.read_text())
        if row['success']:continue
        tr=read_trace(run,row);env=DiagnosticEnv(cfg,'mechanism','sac_naive_occlusion')
        env.reset(seed=row['seed'],options={'case_seed':row['seed']});env.safety=RecordedActions(tr,cfg)
        for z in tr:env.step(normalized(np.array(z['nominal']),cfg))
        assert np.allclose(env.ego,tr[-1]['state_after'],atol=1e-7)
        nav=RouteFollower(cfg,env.legal());safety=DynamicRecoveryFilter(cfg);safety.bind_navigation(nav,env.goal)
        qp_action,_=safety.qp.solve(env.ego,nav.act(env.legal()),env.prev_u,env.belief,env.map)
        safety.prepare(env.belief,env.map);path,controls=safety.rollouts(env.ego,env.prev_u,qp_action)
        valid,margin,dwell,immediate,parked,gaps=safety.evaluate(path)
        maxv=path[:,:,3].max(axis=0);vt=cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])
        static=(gaps[:,:,0]-maxv[None,:]*cfg['dt']/2).min(axis=0)
        dynamic=np.where(gaps[:,:,1]>90,gaps[:,:,1],gaps[:,:,1]-(maxv[None,:]+vt)*cfg['dt']/2).min(axis=0)
        moved=np.linalg.norm(path[-1,:,:2]-env.ego[:2],axis=1)>=.35
        dep,dep_margin=departure_reserve(env.map,env.ego,env.prev_u,cfg)
        r=dict(case_id=row['case_id'],t=35.,legal_active_edges=len(env.belief.active),
               target_present_evaluator_label=row['hidden_exists'],ego=env.ego.tolist(),
               legal_valid_plans=int(valid.sum()),legal_valid_moving_plans=int((valid&moved).sum()),
               static_valid_moving_plans=int(((static>=-1e-6)&parked&moved).sum()),
               dynamic_valid_moving_plans=int(((dynamic>=-1e-6)&parked&moved).sum()),
               best_full_margin=float(margin.max()),best_static_margin=float(static.max()),best_dynamic_margin=float(dynamic.max()),
               forward_static_departure_options=int(dep[0]),departure_margin=float(dep_margin[0]))
        records.append(r);print(json.dumps(r),flush=True)
    save_json(out/'terminal_support_diagnosis.json',records)


if __name__=='__main__':main()
