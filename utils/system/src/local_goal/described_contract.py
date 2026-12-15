"""Compare contracts with the real default proposal as an explicit reference."""
import numpy as np
import torch

from . import rolling_goal_recourse,rolling_goal_env
from .rolling_static_recourse import propose as static_propose
from .mobile_admission import lawful_view
from .current_recourse_features import option_features
from .critical_contract_value import scores
from .modal_contract import ModalContractEnv,Selector as ModalSelector,option_array


def default_features(env,fallback):
    current=env.scheduled['control'] if env.scheduled is not None else env.current
    view=lawful_view(env,env.ego,current,env.belief)
    previous=rolling_goal_recourse.moving
    rolling_goal_recourse.moving=static_propose
    try:
        plan,detail=rolling_goal_recourse.propose(view,env.online_reference)
    finally:
        rolling_goal_recourse.moving=previous
    env._controller_preview_cache=dict(tick=view.tick,state=view.ego.copy(),
        current=view.current.copy(),active=view.belief.active.copy(),
        reference=env.online_reference,plan=plan,detail=detail)
    selected=detail.get('selected') or {}
    descriptor=np.asarray(fallback,np.float32) if plan is None else option_features(env,plan.path,plan.controls)
    return np.r_[descriptor,selected.get('horizon',0)/46.,float(plan is not None)].astype(np.float32)


def described_options(state,descriptors):
    options=option_array(descriptors)
    options[0,:75]=state[-77:-2]
    # Common preview occupies the last75 entries of the original621-state
    # vector. It remains known advisory geometry, not an executed long tail.
    options[-1,:75]=state[546:621]
    return options


class Selector(ModalSelector):
    @torch.inference_mode()
    def choose(self,state,descriptors):
        assert len(state)==self.state_dim and self.option_dim==79
        options=described_options(state,descriptors)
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
            risk_nonincreasing=eligible.cpu().tolist(),device=self.device,
            default_preview_horizon=float(state[-2]*46),default_preview_found=bool(state[-1]),
            hidden_truth_used=False)


class WithDefault:
    def __init__(self,selector,env):
        self.selector=selector
        self.env=env

    def choose(self,state,descriptors):
        preview=default_features(self.env,state[471:546])
        return self.selector.choose(np.r_[state,preview].astype(np.float32),descriptors)


class DescribedContractEnv(ModalContractEnv):
    def configure_contract(self,selector=None,forced=0):
        wrapped=None if selector is None else WithDefault(selector,self)
        super().configure_contract(selector=wrapped,forced=forced)

    def decide(self,observation):
        self._controller_preview_cache=None
        previous=rolling_goal_recourse.propose
        previous_dispatch=rolling_goal_env.propose
        reused=False
        def proposal(view,reference):
            nonlocal reused
            cache=self._controller_preview_cache
            if (cache is not None and cache['tick']==view.tick
                    and reference is cache['reference']
                    and abs(cache['state']-view.ego).max()<1e-8
                    and abs(cache['current']-view.current).max()<1e-8
                    and np.array_equal(cache['active'],view.belief.active)):
                reused=True
                return cache['plan'],dict(cache['detail'],exact_current_preview_reused=True)
            return previous(view,reference)
        rolling_goal_recourse.propose=proposal
        rolling_goal_env.propose=proposal
        try:
            control,timing=super().decide(observation)
        finally:
            rolling_goal_recourse.propose=previous
            rolling_goal_env.propose=previous_dispatch
        timing['current_default_preview_reused']=reused
        return control,timing
