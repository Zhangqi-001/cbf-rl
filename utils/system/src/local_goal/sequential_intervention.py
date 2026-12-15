"""Learn the value of preserving a later intervention opportunity."""
from time import perf_counter
import numpy as np
import torch
from torch import nn

from .intervention import context,candidate_bank,diagnostic_subset,checked_plan,NAMES
from .intervention_value import load as load_effect


def wait_features(x,scores,proposals):
    mask=np.zeros(14,np.float32)
    mask[np.asarray(proposals,int)]=1
    return np.r_[x,np.clip(scores,-2.5,2.5)/2.5,mask].astype(np.float32)


class WaitEnsemble(nn.Module):
    def __init__(self,members=3,hidden=64):
        super().__init__()
        self.members=nn.ModuleList([nn.Sequential(nn.Linear(125,hidden),nn.SiLU(),
            nn.Linear(hidden,32),nn.SiLU(),nn.Linear(32,1)) for _ in range(members)])
        for member in self.members:
            nn.init.zeros_(member[-1].weight)
            nn.init.zeros_(member[-1].bias)

    def forward(self,x):
        return torch.stack([2.5*m(x).squeeze(-1).tanh() for m in self.members])

    @torch.inference_mode()
    def upper_value(self,x,multiplier=.5):
        p=self(x)
        return p.mean(0)+multiplier*p.std(0,unbiased=False)


def load_wait(path):
    q=torch.load(path,map_location='cuda',weights_only=False)
    assert q['format']=='fitted_optional_stopping_v1'
    model=WaitEnsemble(q['members'],q['hidden']).cuda()
    model.load_state_dict(q['state_dict'])
    return model.eval()


def offline_pick(scores,proposals,legal,cfg,wait_value=0.):
    ordered=sorted(proposals,key=lambda a:(-scores[a+1],a))
    floor=max(0.,float(wait_value))+cfg['minimum_improvement']
    for a in ordered[:cfg['maximum_candidate_checks']]:
        if scores[a+1]<=floor:break
        if legal[a+1]:return int(a)
    return -1


class SequentialSelector:
    def __init__(self,cfg,mode,wait_model=None,effect_model=None):
        self.cfg=cfg
        self.mode=mode
        self.effect=effect_model if effect_model is not None else load_effect(cfg['frozen_effect']['path'])
        self.wait=wait_model
        self.attempted=False

    def choose(self,env):
        began=perf_counter()
        ticks=self.cfg['probe_ticks']
        reason=None
        if self.attempted:reason='single_intervention_budget_used'
        elif not min(ticks)<=env.tick<=max(ticks):reason='outside_decision_domain'
        elif self.mode!='point_dense' and env.tick not in ticks:reason='outside_sparse_decision_ticks'
        elif self.mode=='late_only' and env.tick!=max(ticks):reason='fixed_late_rule_wait'
        if reason:
            return dict(tick=env.tick,mode=self.mode,candidate=-1,name='no_op',proposal_ids=[],attempts=[],
                scores=None,heads=None,wait_upper=None,reason=reason,proposal_ms=0.,inference_ms=0.,
                selected_suffix_check_ms=0.,selection_ms=1000*(perf_counter()-began),
                full_task_rollouts_online=0,online_hidden_truth_used=False,persistent_certified=False)
        t=perf_counter()
        pack=candidate_bank(env,self.cfg['parameters'],full=False)
        proposals=diagnostic_subset(pack)
        proposal_ms=1000*(perf_counter()-t)
        t=perf_counter()
        x=context(env)
        scores,heads=self.effect.numpy_scores(x,pack['descriptors'])
        wait=0.
        if self.mode=='learned_wait' and env.tick<max(ticks):
            xx=torch.as_tensor(wait_features(x,scores,proposals)[None],device='cuda')
            wait=float(self.wait.upper_value(xx,self.cfg['wait_uncertainty_multiplier'])[0].item())
        inference_ms=1000*(perf_counter()-t)
        ordered=sorted(proposals,key=lambda a:(-scores[a+1],a))
        attempts=[];selected=-1
        t=perf_counter()
        for a in ordered[:self.cfg['maximum_candidate_checks']]:
            if scores[a+1]<=max(0.,wait)+self.cfg['minimum_improvement']:break
            plan=checked_plan(env,pack,a,self.cfg['parameters'])
            attempts.append(dict(candidate=a,name=NAMES[a],finite=plan is not None))
            if plan is not None:
                selected=a;env.set_branch(plan);self.attempted=True;break
        check_ms=1000*(perf_counter()-t)
        if selected>=0:reason='selected'
        elif not proposals:reason='no_short_legal_proposal'
        elif max((scores[a+1] for a in proposals),default=0.)<=max(0.,wait)+self.cfg['minimum_improvement']:
            reason='retain_later_opportunity' if wait>0. else 'gain_below_noop'
        else:reason='no_checked_finite_suffix'
        return dict(tick=env.tick,mode=self.mode,candidate=selected,name='no_op' if selected<0 else NAMES[selected],
            proposal_ids=proposals,attempts=attempts,scores=scores.tolist(),heads=heads.tolist(),wait_upper=wait,
            reason=reason,proposal_ms=proposal_ms,inference_ms=inference_ms,selected_suffix_check_ms=check_ms,
            selection_ms=1000*(perf_counter()-began),full_task_rollouts_online=0,
            online_hidden_truth_used=False,persistent_certified=False)
