"""Predict the consequences of changing the controller, directly and jointly."""
from pathlib import Path

import numpy as np
import torch

from .current_recourse_value import Value
from .described_contract import described_options


EVENTS=['preserved_success','rescued_task','lost_success','new_contact',
    'unchanged_failure','removed_contact_without_success']
EVENT_VALUES=(0.,1.,-2.,-5.,0.,.25)


def effects(prediction,pessimism=.5):
    probability=prediction.softmax(-1)
    value=(probability*prediction.new_tensor(EVENT_VALUES)).sum(-1)
    result=value.mean(0)-pessimism*value.std(0,unbiased=False)
    result[0]=0.
    return result


class Selector:
    def __init__(self,root,device='cpu',pessimism=.5,threshold=.02,risk_gate=True):
        self.device=device
        self.pessimism=pessimism
        self.threshold=threshold
        checkpoint=torch.load(Path(root)/'best.pt',map_location=device,weights_only=False)
        self.normalization=checkpoint['normalization']
        self.state_dim=checkpoint['state_dim']
        self.models=[]
        for weights in checkpoint['models']:
            model=Value(self.state_dim,79,outputs=6).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim,np.float32),[])

    @torch.inference_mode()
    def choose(self,state,descriptors):
        assert len(state)==self.state_dim
        options=described_options(state,descriptors)
        states=np.repeat(np.asarray(state,dtype=np.float32)[None],len(options),axis=0)
        norm=self.normalization
        s=torch.as_tensor(np.clip((states-norm['state_mean'])/norm['state_scale'],-10,10),device=self.device)
        a=torch.as_tensor(np.clip((options-norm['option_mean'])/norm['option_scale'],-10,10),device=self.device)
        prediction=torch.stack([m(s,a) for m in self.models])
        score=effects(prediction,self.pessimism)
        choice=int(score.argmax())
        if float(score[choice])<self.threshold:
            choice=0
        return choice,dict(selected=choice,relative_scores=score.cpu().tolist(),
            relative_event_probability=prediction.softmax(-1).mean(0).cpu().tolist(),
            relative_event_names=EVENTS,device=self.device,hidden_truth_used=False,
            prediction='Direct paired change in task outcome, rather than subtraction of independent endpoint values.')
