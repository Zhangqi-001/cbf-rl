"""Choose an executable prefix together with its real handoff controller."""
import numpy as np
import torch

from .critical_contract import CriticalContractEnv
from .critical_contract_value import Selector as FixedSelector, scores


def option_array(descriptors):
    n=len(descriptors)
    options=np.zeros((2*n+2,79),np.float32)
    options[0,75]=options[-1,76]=1.
    if n:
        options[1:n+1,:75]=options[n+1:2*n+1,:75]=np.asarray(descriptors)
        options[1:n+1,77]=1.
        options[n+1:2*n+1,77]=.5
        options[n+1:2*n+1,78]=1.
    return options


class Selector(FixedSelector):
    @torch.inference_mode()
    def choose(self,state,descriptors):
        assert len(state)==self.state_dim and self.option_dim==79
        options=option_array(descriptors)
        states=np.repeat(np.asarray(state,dtype=np.float32)[None],len(options),axis=0)
        norm=self.normalization
        s=torch.as_tensor(np.clip((states-norm['state_mean'])/norm['state_scale'],-10,10),device=self.device)
        a=torch.as_tensor(np.clip((options-norm['option_mean'])/norm['option_scale'],-10,10),device=self.device)
        prediction=torch.stack([m(s,a) for m in self.models])
        score,eligible=scores(prediction,self.pessimism,self.risk_gate)
        choice=int(score.argmax())
        if float(score[choice])<self.threshold:
            choice=0
        return choice,dict(selected=choice,relative_scores=score.cpu().tolist(),
            outcome_probability=prediction[...,:5].softmax(-1).mean(0).cpu().tolist(),
            risk_nonincreasing=eligible.cpu().tolist(),device=self.device,hidden_truth_used=False)


class Router:
    def __init__(self,selector,forced):
        self.selector=selector
        self.forced=forced

    def choose(self,state,descriptors):
        n=len(descriptors)
        choice,detail=(self.forced,{}) if self.selector is None else self.selector.choose(state,descriptors)
        choice=int(choice)
        assert 0<=choice<=2*n+1
        short=n<choice<=2*n
        actual=n+1 if choice==2*n+1 else choice-n if short else choice
        terminal=choice in [0,2*n+1]
        return actual,dict(detail,contract_choice=choice,selected_common=choice==2*n+1,
            hold_intervals=0 if terminal else 5 if short else 10,
            continuation='common' if short or choice==2*n+1 else 'rolling')


class ModalContractEnv(CriticalContractEnv):
    def configure_contract(self,selector=None,forced=0):
        super().configure_contract(selector=Router(selector,forced))
        self.modal_common=False

    def decide(self,observation):
        if self.modal_common and self.contract_until is not None and self.tick>=self.contract_until:
            self.contract_until=None
            self.rolling_detected=False
            self.prefix_plan=None
            self.online_reference=None
        control,timing=super().decide(observation)
        event=timing['critical_contract']
        if event is not None:
            selection=event['selection']
            event['contract_choice']=selection['contract_choice']
            if event['mode']=='maneuver_then_current':
                self.modal_common=selection['continuation']=='common'
                duration=selection['hold_intervals']
                self.contract_until=self.tick+duration
                self.prefix_until=self.contract_until
                self.online_next=self.contract_until
                event.update(hold_intervals=duration,continuation=selection['continuation'],
                    mode='maneuver_then_'+selection['continuation'])
        return control,timing
