"""Paired task-effect prediction and bounded optional intervention selection."""
from time import perf_counter
import numpy as np
import torch
from torch import nn

from .intervention import context,candidate_bank,diagnostic_subset,checked_plan,NAMES,DESCRIPTOR_DIM


class EffectMember(nn.Module):
    def __init__(self,no_queue=False,hidden=96):
        super().__init__()
        self.no_queue=no_queue
        self.context=nn.Sequential(nn.Linear(96,hidden),nn.SiLU(),nn.Linear(hidden,64),nn.SiLU())
        self.action=nn.Linear(DESCRIPTOR_DIM,64)
        self.head=nn.Sequential(nn.Linear(128+DESCRIPTOR_DIM,64),nn.SiLU(),nn.Linear(64,7))

    def forward(self,x,d):
        if self.no_queue:
            x=torch.cat([x[:,:72],torch.zeros_like(x[:,72:])],1)
            # Keep action family; remove every queue-dependent rollout field.
            d=torch.cat([d[:,:14],torch.zeros_like(d[:,14:])],1)
        z=self.context(x)
        return self.head(torch.cat([z,z*self.action(d).tanh(),d],1))


class EffectEnsemble(nn.Module):
    def __init__(self,variant='learned',members=3,hidden=96):
        super().__init__()
        self.variant=variant
        self.members=nn.ModuleList([EffectMember(variant=='no_queue',hidden) for _ in range(members)])

    def raw(self,x,d):
        return torch.stack([m(x,d) for m in self.members])

    def scores(self,x,d):
        n,k=d.shape[:2]
        raw=self.raw(x[:,None].expand(-1,k,-1).reshape(-1,96),d.reshape(-1,DESCRIPTOR_DIM))
        raw=raw.reshape(len(self.members),n,k,7)
        probabilities=raw[...,:6].sigmoid()
        if self.variant=='no_task':
            utility=-probabilities[...,4]-.05*(1-probabilities[...,2])
        else:
            utility=2.5*raw[...,6].tanh()
        delta=utility-utility[:,:,:1]
        return delta.mean(0)-.5*delta.std(0,unbiased=False),probabilities.mean(0)

    @torch.inference_mode()
    def numpy_scores(self,x,descriptors):
        device=next(self.parameters()).device
        xx=torch.as_tensor(x[None],dtype=torch.float32,device=device)
        dd=torch.as_tensor(np.concatenate([np.zeros((1,DESCRIPTOR_DIM),np.float32),descriptors])[None],device=device)
        score,heads=self.scores(xx,dd)
        return score[0].cpu().numpy(),heads[0].cpu().numpy()


def load(path,device='cuda'):
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    assert checkpoint['format']=='optional_intervention_effect_v1'
    model=EffectEnsemble(checkpoint['variant'],checkpoint['members'],checkpoint['hidden']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


class Selector:
    def __init__(self,definition,mode='learned',model=None):
        self.definition=definition
        self.mode=mode
        self.model=model
        self.attempted=False

    def choose(self,env):
        began=perf_counter()
        first,last=min(self.definition['probe_ticks']),max(self.definition['probe_ticks'])
        if self.attempted or not first<=env.tick<=last:
            return dict(tick=env.tick,mode=self.mode,candidate=-1,name='no_op',proposal_ids=[],attempts=[],scores=None,heads=None,
                reason='single_intervention_budget_used' if self.attempted else 'outside_collected_decision_time_domain',
                proposal_ms=0.,inference_ms=0.,selected_suffix_check_ms=0.,selection_ms=1000*(perf_counter()-began),
                full_task_rollouts_online=0,online_hidden_truth_used=False,persistent_certified=False)
        proposal_start=perf_counter()
        packed=candidate_bank(env,self.definition['parameters'],full=False)
        proposals=diagnostic_subset(packed)
        proposal_ms=1000*(perf_counter()-proposal_start)
        inference_start=perf_counter()
        heads=None
        if self.mode=='heuristic':
            # Nonlearning comparison uses the same proposal and suffix checks.
            # Zero remains the no-op score; no full-task labels are consulted.
            score=np.r_[0.,[r['prefix_progress']-.05*r['prefix_travel'] for r in packed['descriptions']]]
        else:
            score,heads=self.model.numpy_scores(context(env),packed['descriptors'])
        inference_ms=1000*(perf_counter()-inference_start)
        ordered=sorted(proposals,key=lambda a:(-score[a+1],a))
        attempts=[]
        selected=-1
        check_start=perf_counter()
        for a in ordered[:self.definition['maximum_candidate_checks']]:
            if score[a+1]<=self.definition['learning']['minimum_improvement']:
                break
            plan=checked_plan(env,packed,a,self.definition['parameters'])
            attempts.append(dict(candidate=a,name=NAMES[a],finite=plan is not None))
            if plan is not None:
                selected=a
                env.set_branch(plan)
                self.attempted=True
                break
        check_ms=1000*(perf_counter()-check_start)
        return dict(tick=env.tick,mode=self.mode,candidate=selected,
            name='no_op' if selected<0 else NAMES[selected],
            proposal_ids=proposals,attempts=attempts,scores=score.tolist(),
            heads=None if heads is None else heads.tolist(),
            proposal_ms=proposal_ms,inference_ms=inference_ms,selected_suffix_check_ms=check_ms,
            selection_ms=1000*(perf_counter()-began),full_task_rollouts_online=0,
            online_hidden_truth_used=False,persistent_certified=False)
