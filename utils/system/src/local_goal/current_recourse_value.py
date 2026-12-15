"""Action-conditioned relative values for a short maneuver and real handoff."""
from pathlib import Path
import numpy as np
import torch
from torch import nn


class Value(nn.Module):
    def __init__(self,state_dim,option_dim,outputs=5):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(state_dim,128),nn.LayerNorm(128),nn.SiLU(),
            nn.Linear(128,96),nn.SiLU())
        self.option=nn.Sequential(nn.Linear(option_dim,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.joint=nn.Sequential(nn.Linear(288,128),nn.SiLU(),nn.Linear(128,64),
            nn.SiLU(),nn.Linear(64,outputs))

    def forward(self,state,option):
        s,a=self.state(state),self.option(option)
        return self.joint(torch.cat([s,a,s*a],dim=-1))


def utility(outcomes):
    # Columns: success, geometric contact, timeout, conservative-only flag,
    # remaining task reward and duration. The joint objective penalizes contact.
    o=np.asarray(outcomes)
    return 3*o[...,0]-10*o[...,1]-o[...,2]-3*o[...,3]+.1*o[...,4]/100.-.001*o[...,5]


def outcome_value(prediction):
    probability=prediction[:,:,:4].softmax(-1)
    return (3*probability[:,:,0]-10*probability[:,:,1]-probability[:,:,2]-
        3*probability[:,:,3])/5.


class Selector:
    def __init__(self,root,device='cuda',consistent=False):
        self.root=Path(root);self.device=device;self.models=[]
        self.consistent=consistent
        checkpoint=torch.load(self.root/'best.pt',map_location=device,weights_only=False)
        self.normalization=checkpoint['normalization']
        self.state_dim=checkpoint['state_dim'];self.option_dim=checkpoint['option_dim']
        self.common_contract=checkpoint.get('common_contract',False)
        self.controller_descriptors=checkpoint.get('controller_descriptors',False)
        self.coherent=checkpoint.get('coherent_outcomes',False)
        for weights in checkpoint['models']:
            model=Value(self.state_dim,self.option_dim,outputs=4 if self.coherent else 5).to(device)
            model.load_state_dict(weights);model.eval();self.models.append(model)
        self.choose(np.zeros(self.state_dim,np.float32),[])

    @torch.inference_mode()
    def choose(self,state,descriptors):
        extra=2 if self.common_contract else 1
        n=len(descriptors)+extra
        states=np.repeat(np.asarray(state,dtype=np.float32)[None],n,axis=0)
        options=np.zeros((n,self.option_dim),np.float32)
        options[0,-extra]=1.
        if self.common_contract:
            options[-1,-1]=1.
        if descriptors:
            options[1:1+len(descriptors),:-extra]=np.asarray(descriptors)
        norm=self.normalization
        states=(states-norm['state_mean'])/norm['state_scale']
        options=(options-norm['option_mean'])/norm['option_scale']
        st=torch.as_tensor(states,device=self.device)
        op=torch.as_tensor(options,device=self.device)
        predictions=torch.stack([m(st,op) for m in self.models])
        value=outcome_value(predictions) if self.coherent else predictions[:,:,4]
        relative=value-value[:,0:1]
        score=relative.mean(0)-relative.std(0,unbiased=False)
        eligibility=None
        if self.consistent:
            probability=predictions[:,:,:4].softmax(-1) if self.coherent else predictions[:,:,:4].sigmoid()
            joint=(3*probability[:,:,0]-10*probability[:,:,1]-
                probability[:,:,2]-3*probability[:,:,3])/5.
            outcome_relative=joint-joint[:,0:1]
            outcome_score=outcome_relative.mean(0)-outcome_relative.std(0,unbiased=False)
            eligibility=(probability[:,:,1]<=probability[:,0:1,1]+1e-8).all(0)
            score=torch.minimum(score,outcome_score)
            score=torch.where(eligibility,score,torch.full_like(score,-1e6))
        score[0]=0.
        index=int(score.argmax().item())
        return index,dict(relative_scores=score.cpu().tolist(),
            predictions=predictions.mean(0).cpu().tolist(),
            outcome_consistency_gate=self.consistent,
            coherent_joint_outcomes=self.coherent,
            risk_nonincreasing=None if eligibility is None else eligibility.cpu().tolist(),
            selected_common=bool(self.common_contract and index==n-1),
            selected=index,device=self.device,hidden_truth_used=False)
