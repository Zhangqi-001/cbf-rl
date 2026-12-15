"""Nine fixed semantic slots over the unchanged 3A finite recovery checks."""
from time import perf_counter
import numpy as np
from src.stage3a.safety import CommonRecovery,wrap
from src.stage2.safety import SCALE

SLOTS=['brake','route_slow','route_cruise','left_gentle','right_gentle','left_sharp','right_sharp','local_qp','continuation_or_emergency']


class PrimitiveRecovery(CommonRecovery):
    def __init__(self,cfg,navigator,goal):
        super().__init__(cfg,navigator,goal,'primitive')
        self.selected_slot=0;self.last_slot=-1;self.slot_pack=None

    def prepare_view(self,state,previous,belief,map_):
        p=super().prepare_view(state,previous,belief,map_)
        if self.slot_pack is not None and self.slot_pack['source'] is p:return p
        started=perf_counter();n=len(self.policies);policy=np.asarray(self.policies)
        groups=[[n],[2*n],[2*n+2]]
        for sign,amount in [(1,.5),(-1,.5),(1,1),(-1,1)]:
            groups.append((n+np.flatnonzero(np.isclose(policy[:,1],sign*amount*self.cfg['kmax']))).tolist())
        groups.extend([list(range(n)),[2*n+3] if self.committed is not None else []])
        indices=[];mask=[]
        for group in groups:
            if not group:indices.append(-1);mask.append(False);continue
            eligible=[i for i in group if p['valid'][i]]
            # Slot identity is fixed; variations in speed/duration inside a
            # directional slot use one shared deterministic local route score.
            candidates=eligible or group
            chosen=min(candidates,key=lambda i:p['score'][i]) if eligible else max(candidates,key=lambda i:p['margin'][i])
            indices.append(chosen);mask.append(bool(eligible))
        indices=np.array(indices);mask=np.array(mask,bool)
        features=[];potential=self.navigator.distance(state[:2])[0]
        for i,valid in zip(indices,mask):
            if i<0:features.append(np.zeros(9));continue
            features.append(np.r_[p['controls'][0,i]/[2.,self.cfg['kmax']],
                (potential-p['route'][i])/8.,np.linalg.norm(p['path'][12,i,:2]-state[:2])/3.,
                p['path'][12,i,3]/self.cfg['vmax'],p['direction'][i]/np.pi,
                np.clip(p['margin'][i],-1,1),np.clip(p['dwell'][i],-1,1),float(valid)])
        self.slot_pack=dict(source=p,indices=indices,valid=mask,features=np.clip(features,-1,1),groups=groups,
            compact_generation_ms=1000*(perf_counter()-started))
        return p

    def sampling_mask(self):
        mask=self.slot_pack['valid'].copy()
        if not mask.any():mask[8]=True # A dispatch token, explicitly not a safe physical candidate.
        return mask

    def heuristic(self):
        valid=np.flatnonzero(self.slot_pack['valid']);p=self.pack
        if len(valid):return int(min(valid,key=lambda slot:p['score'][self.slot_pack['indices'][slot]]))
        return 8

    def solve(self,state,nominal,previous,belief,map_):
        started=perf_counter();p=self.prepare_view(state,previous,belief,map_);s=self.slot_pack
        proposed=int(self.selected_slot);index=int(s['indices'][proposed]);proposed_valid=bool(s['valid'][proposed])
        if proposed_valid:executed=proposed
        elif np.any(s['valid']):
            if index<0:executed=self.heuristic()
            else:
                options=np.flatnonzero(s['valid'])
                executed=int(min(options,key=lambda j:np.sum(((p['controls'][0,s['indices'][j]]-p['controls'][0,index])/SCALE)**2)+.05*p['score'][s['indices'][j]]))
        else:executed=8
        certified=bool(s['valid'][executed])
        chosen=int(s['indices'][executed])
        if not certified:
            # Same explicit best-effort fallback rule as 3A, outside the mask.
            # This never turns failed candidates into valid sampling options.
            options=np.flatnonzero(p['immediate']>=-1e-6)
            if not len(options):options=np.arange(len(p['valid']))
            chosen=int(options[np.argmax(p['margin'][options]-.005*p['score'][options])])
        u=p['controls'][0,chosen].copy();lo,hi=self.bounds(previous)
        assert np.all(u>=lo-1e-8) and np.all(u<=hi+1e-8)
        intended=p['controls'][0,index] if index>=0 else u
        correction=float(np.linalg.norm((u-intended)/SCALE))
        switched=self.last_slot>=0 and self.last_slot!=executed
        self.committed=p['controls'][:,chosen].copy()
        self.last_intent=np.array([p['path'][12,chosen,3]/self.cfg['vmax'],p['direction'][chosen]/np.pi])
        self.previous_intervention=correction;self.last_slot=executed
        status=dict(qp_status='not_run_primitive_finite_filter',qp_infeasible=False,qp_numerical_failure=False,qp_iterations=0,
            backup_used=not proposed_valid,backup_failure=not certified,rate_override=False,intervention=correction,
            backup_margin=float(p['margin'][chosen]),proximal_weight=0.,safety_compute_ms=1000*(perf_counter()-started))
        self.detail=dict(**status,finite_recovery_valid=certified,selected_plan=chosen,selected_slot=proposed,executed_slot=executed,
            proposed_valid=proposed_valid,invalid_proposal=not proposed_valid,emergency_only=not np.any(s['valid']),
            physical_valid_mask=s['valid'].tolist(),sampler_mask=self.sampling_mask().tolist(),slot_indices=s['indices'].tolist(),
            valid_plans=int(p['valid'].sum()),valid_moving_plans=int((p['valid']&p['moving']).sum()),valid_slots=int(s['valid'].sum()),
            slot_switch=switched,execution_correction=correction,first_step_modified=correction>1e-8,
            candidate_count=len(p['valid']),compact_candidate_count=9,dwell_margin=float(p['dwell'][chosen]),
            preparation_ms=p['preparation_ms'],support_ms=p['support_ms'],proposal_ms=p['proposal_ms'],
            rollout_ms=p['rollout_ms'],distance_ms=p['distance_ms'],compact_generation_ms=s['compact_generation_ms'],
            predicted_next_state=p['path'][1,chosen].tolist(),planned_states=p['path'][:,chosen].tolist(),planned_controls=self.committed.tolist())
        self.signature=None
        return u,status
