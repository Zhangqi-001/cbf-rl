"""Paired full-outcome critic; uncertainty is a heuristic, never a certificate."""
from pathlib import Path
import torch
from torch import nn


class OutcomeModel(nn.Module):
    def __init__(self,no_queue=False,no_task=False):
        super().__init__();self.no_queue=no_queue;self.no_task=no_task
        self.encoder=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.film=nn.Linear(3,256)
        self.head=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,7))

    def forward(self,x,descriptor):
        if self.no_queue:
            x=torch.cat([x[:,:72],torch.zeros_like(x[:,72:])],1)
        z=self.encoder(x);scale,shift=self.film(descriptor).chunk(2,1)
        return self.head(z*(1+.1*scale)+.1*shift)

    def predictions(self,x,descriptor):
        z=self(x,descriptor)
        return torch.cat([z[:,:6].sigmoid(),1.5*z[:,6:].tanh()],1)


class CenteredOutcomeModel(nn.Module):
    """State-conditioned action effects with an exact zero-effect anchor."""
    def __init__(self,no_queue=False,no_task=False):
        super().__init__();self.no_queue=no_queue;self.no_task=no_task
        self.encoder=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.base=nn.Linear(64,7)
        self.coefficients=nn.Linear(64,7*7)

    def forward(self,x,descriptor):
        if self.no_queue:x=torch.cat([x[:,:72],torch.zeros_like(x[:,72:])],1)
        z=self.encoder(x);v=descriptor[:,0]/.22;k=descriptor[:,1]/.48;h=descriptor[:,2]
        phi=torch.stack([v,k,v*k,v.square(),k.square(),v*h,k*h],1)
        effects=(self.coefficients(z).reshape(-1,7,7)*phi[:,None,:]).sum(2)
        return self.base(z),effects

    def predictions(self,x,descriptor):
        base,effects=self(x,descriptor)
        return torch.cat([(base[:,:6]+effects[:,:6]).sigmoid(),
            1.5*base[:,6:].tanh()+1.5*effects[:,6:].tanh()],1)


class Ensemble(nn.Module):
    def __init__(self,count=3,no_queue=False,no_task=False,architecture='film',risk_weight=1.,score_version='paired_task_v1'):
        super().__init__();kind=CenteredOutcomeModel if architecture=='centered' else OutcomeModel
        self.members=nn.ModuleList([kind(no_queue,no_task) for _ in range(count)])
        self.no_task=no_task;self.architecture=architecture;self.risk_weight=float(risk_weight)
        self.score_version=score_version
        self.candidate_descriptors=None

    def score(self,x,action):
        # SAC action is a normalized residual held for 12 physical ticks.
        descriptor=torch.cat([.5*action,torch.ones_like(action[:,:1])],1)
        pred=torch.stack([m.predictions(x,descriptor) for m in self.members])
        zero=torch.cat([torch.zeros_like(action),torch.ones_like(action[:,:1])],1)
        anchor=torch.stack([m.predictions(x,zero) for m in self.members])
        if self.score_version=='paired_task_v1':
            utility=pred[:,:,6] if not self.no_task else -pred[:,:,4]
            base=anchor[:,:,6] if not self.no_task else -anchor[:,:,4]
        elif self.no_task:
            utility=-torch.stack([1-pred[:,:,0],1-pred[:,:,1],1-pred[:,:,2],
                                  pred[:,:,4],pred[:,:,5]],2).amax(2)
            base=-torch.stack([1-anchor[:,:,0],1-anchor[:,:,1],1-anchor[:,:,2],
                               anchor[:,:,4],anchor[:,:,5]],2).amax(2)
        else:
            risk=torch.stack([1-pred[:,:,0],1-pred[:,:,1],1-pred[:,:,2],
                              pred[:,:,4],pred[:,:,5]],2).amax(2)
            base_risk=torch.stack([1-anchor[:,:,0],1-anchor[:,:,1],1-anchor[:,:,2],
                                   anchor[:,:,4],anchor[:,:,5]],2).amax(2)
            utility=pred[:,:,6]-self.risk_weight*risk
            base=anchor[:,:,6]-self.risk_weight*base_risk
        advantage=utility-base
        score=advantage.mean(0)-.5*torch.sqrt(advantage.var(0,unbiased=False)+1e-8)
        # The labeled actions form a pentagon, not their bounding rectangle.
        # Softly discourage unsupervised actions outside the branch-supported
        # maneuver hull instead of dropping all recourse-gradient information.
        v,k=descriptor[:,0],descriptor[:,1]
        turn_limit=torch.where(v<0,.48*(1+v/.22),.48-(.20/.18)*v)
        if self.score_version=='paired_task_v1':
            supported=(v>=-.22)&(v<=.18)&(k.abs()<=turn_limit+1e-7)
            return torch.where(supported,score,torch.zeros_like(score))
        excess_v=torch.relu(v-.18)+torch.relu(-.22-v)
        excess_k=torch.relu(k.abs()-turn_limit)
        outside=torch.sqrt(excess_v.square()+excess_k.square()+1e-8)
        return score-5.*outside


def load_value(path,device='cpu',require_gate=True):
    data=torch.load(path,map_location=device,weights_only=False)
    if require_gate:assert data['decision_value_supported'],'Outcome critic has not passed the grouped action-value gate'
    if data.get('format')=='masked_outcome_v3':
        from .outcome_v3 import load
        return load(data,device)
    model=Ensemble(data['members'],data['no_queue'],data['no_task'],data.get('architecture','film'),
        data.get('risk_weight',1.),data.get('score_version','paired_task_v1')).to(device)
    model.load_state_dict(data['state_dict']);model.candidate_descriptors=data.get('candidate_descriptors')
    return model.eval()
