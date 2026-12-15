"""Batch exact optional continuations without changing their selection order."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import joint_recourse as joint
from .proposal_refresh import RefreshModelEnv, RefreshWallEnv
from .terminal_extension_scratch import scratch_routes
from .terminal_extension_fast import initialize_routes
from .window_chain import NAMES
from src.stage3e.execution import propagated, prediction
from src.stage2b.motion import move_batch


def batch_bank(safeties, states, previous):
    """Same fourteen laws, same arithmetic, shared nearest-node queries."""
    c=safeties[0].cfg;n=len(safeties);m=len(NAMES)
    path=np.empty((safeties[0].steps+1,n,m,4));controls=np.empty((safeties[0].steps,n,m,2))
    path[0]=states[:,None];last=np.repeat(previous[:,None],m,axis=1)
    rates=np.asarray([c['a_rate'],c['k_rate']])*c['dt'];speeds=np.tile([1.2,1.6,2.],n)
    tables=[];node_tree=safeties[0].navigator.node_tree
    for name in ['navigator','lookout','_chain_forecast']:
        routes=[getattr(s,name) for s in safeties]
        assert all(r.node_tree is node_tree for r in routes)
        tables.append(np.stack([r.waypoints for r in routes]))
    for tick in range(safeties[0].steps):
        desired=np.tile([c['amin'],0.],(n,m,1))
        if tick<safeties[0].brake_tick:
            for start,table in zip([0,3,7],tables):
                x=path[tick,:,start:start+3].reshape(-1,4)
                indices=safeties[0].navigator.nearest(x[:,:2]).reshape(n,3)
                point=table[np.arange(n)[:,None],indices].reshape(-1,2)
                rel=point-x[:,:2]
                error=(np.arctan2(rel[:,1],rel[:,0])-x[:,2]+np.pi)%(2*np.pi)-np.pi
                desired[:,start:start+3]=np.c_[
                    np.clip(1.8*(speeds-x[:,3]),c['amin'],c['amax']),
                    np.clip(2*np.sin(error)/np.maximum(.5,np.linalg.norm(rel,axis=1)),
                        -c['kmax'],c['kmax'])].reshape(n,3,2)
            desired[:,10:,0]=np.clip(1.8*(1.2-path[tick,:,10:,3]),c['amin'],c['amax'])
            desired[:,10:,1]=[-.65,-.35,.35,.65]
        controls[tick]=np.clip(desired,np.maximum([c['amin'],-c['kmax']],last-rates),
            np.minimum([c['amax'],c['kmax']],last+rates))
        path[tick+1]=move_batch(path[tick],controls[tick],c['dt'],c['vmax'])
        last=controls[tick]
    return path,controls


def extension_pack(env,options,comparison_end_tick,forecast_cache):
    safeties=[];leads=[];previous=[]
    for option in options:
        p=np.asarray(option[3]);u=np.asarray(option[4]);future=propagated(env.belief,env.tick+len(u))
        safety=scratch_routes(env);initialize_routes(safety,p[-1],future,env.parameters,forecast_cache)
        safeties.append(safety);leads.append(prediction(p[-1],[u[-1]],env.cfg)[-1]);previous.append(u[-1])
    suffix,backup_inputs=batch_bank(safeties,np.asarray(leads),np.asarray(previous))
    size=int(comparison_end_tick-env.tick);n=len(options);m=len(NAMES)
    whole=np.empty((size+1,n*m,4));inputs=np.empty((size,n*m,2));natural=[];pads=[]
    for k,option in enumerate(options):
        block=slice(k*m,(k+1)*m);p=np.asarray(option[3]);u=np.asarray(option[4])
        whole[:len(p),block]=p[:,None];whole[len(p):len(p)+len(suffix),block]=suffix[:,k]
        inputs[:len(u),block]=u[:,None];inputs[len(u),block]=u[-1]
        inputs[len(u)+1:len(u)+1+len(backup_inputs),block]=backup_inputs[:,k]
        end=env.tick+len(u)+1+len(backup_inputs);pad=int(comparison_end_tick-end);assert pad>=0
        natural.append(end);pads.append(pad)
        for j in range(size-pad,size):
            inputs[j,block]=inputs[j-1,block]
            whole[j+1,block]=move_batch(whole[j,block],inputs[j,block],env.cfg['dt'],env.cfg['vmax'])
    rates=np.asarray([env.cfg['a_rate'],env.cfg['k_rate']])*env.cfg['dt']
    rate_error=np.max(abs(np.diff(inputs,axis=0))-rates,axis=(0,2))
    bounds=(inputs[:,:,0].min(0)>=env.cfg['amin']-1e-8)&(inputs[:,:,0].max(0)<=env.cfg['amax']+1e-8)&(abs(inputs[:,:,1]).max(0)<=env.cfg['kmax']+1e-8)
    margins=env.safety.adjusted(whole,env.belief.tick)
    rest=(whole[-1,:,3]==0)&(inputs[-1,:,0]<=0)
    full=margins.min(axis=(0,2));valid=(full>=-1e-6)&rest&bounds&(rate_error<=1e-8)
    results=[]
    for k,option in enumerate(options):
        block=slice(k*m,(k+1)*m)
        results.append(dict(original_end_tick=option[1].end_tick,natural_extension_end_tick=natural[k],
            extension_end_tick=int(comparison_end_tick),padded_hold_intervals=pads[k],
            valid_extensions=int(valid[block].sum()),
            best_extension_margin=float(np.max(np.where((rest&bounds&(rate_error<=1e-8))[block],full[block],-np.inf))),
            valid_families=[NAMES[i] for i in np.flatnonzero(valid[block])],source_belief_whole_path=True,
            future_observations_assumed=False,online_hidden_truth_used=False,persistent_certified=False))
    return dict(results=results,whole=whole,inputs=inputs,margins=margins,
        bank_path=suffix,bank_inputs=backup_inputs,origin=env.belief.tick)


class BatchTerminalExtensionMixin:
    reference_probe=None

    @contextmanager
    def decision_hook(self):
        previous=joint.choose
        def choose(env,options):
            selected,detail=previous(env,options)
            if len(options)<2:return selected,detail
            began=perf_counter();static=detail['selected_index'];best=static;checks=[];cache={}
            end=max(o[1].end_tick for o in options)+self.safety.steps+1
            scores=np.asarray(detail['candidate_task_scores'])
            order=[static]+[int(i) for i in np.argsort(scores,kind='stable') if i!=static]
            computed=0
            # Preserve the original early return for a feasible static winner.
            # If unknown, compute every remaining option as one batched bank.
            for indices in [[static],order[1:]]:
                candidates=[options[i] for i in indices]
                pack=extension_pack(env,candidates,end,cache);computed+=len(candidates)
                if self.reference_probe is not None:self.reference_probe(env,candidates,end,pack)
                found=False
                for i,result in zip(indices,pack['results']):
                    checks.append(dict(candidate=i,**result))
                    if result['valid_extensions']:best=i;found=True;break
                if found:break
            self.extension_checks.append(dict(tick=self.tick,original_selected_index=static,
                selected_index=best,changed=best!=static,checked_candidates=len(checks),checks=checks,
                common_absolute_comparison_end_tick=end,no_known_extension=not any(c['valid_extensions'] for c in checks),
                measured_extension_ms=1000*(perf_counter()-began),extended_plan_dispatched=False,
                preference_only=True,persistent_certified=False,computed_candidates=computed,
                reference_checks_included_in_measured_time=self.reference_probe is not None))
            detail.update(selected_index=best,selected_kind=options[best][0],selected_first=options[best][1].first,
                selected_suffix=options[best][1].suffix,pre_extension_static_index=static,
                terminal_extension_preference_changed=best!=static)
            return options[best],detail
        joint.choose=choose
        try:
            with super().decision_hook():yield
        finally:joint.choose=previous

    def reset(self,**kwargs):
        self.reference_candidate_checks=0
        return super().reset(**kwargs)

    def decide(self,observation):
        self.extension_checks=[]
        control,timing=super().decide(observation)
        timing.update(terminal_extension_checks=self.extension_checks,terminal_extension_preference=True,
            common_absolute_extension_endpoint=True,extra_window_is_persistent_certificate=False,
            batched_exact_terminal_extension=True)
        return control,timing


class BatchTerminalModelEnv(BatchTerminalExtensionMixin,RefreshModelEnv):pass


class BatchTerminalWallEnv(BatchTerminalExtensionMixin,RefreshWallEnv):pass
