"""Frozen pairwise tree ranking over physically labelled continuation contracts."""
from pathlib import Path
import numpy as np
from catboost import CatBoostRanker
from .common import read


class Selector:
    controller_descriptors=True

    def __init__(self,root):
        root=Path(root);cfg=read(root/'config.json')
        self.option_dim=cfg['option_dim'];self.models=[]
        for i in range(cfg['members']):
            m=CatBoostRanker();m.load_model(root/f'member_{i}.cbm');self.models.append(m)

    def choose(self,state,descriptors):
        n=len(descriptors)+2
        options=np.zeros((n,self.option_dim),np.float32)
        options[0,-2]=1.;options[-1,-1]=1.
        if descriptors:options[1:1+len(descriptors),:-2]=descriptors
        states=np.repeat(np.asarray(state,dtype=np.float32)[None],n,axis=0)
        x=np.c_[states,options]
        p=np.asarray([m.predict(x,thread_count=1) for m in self.models])
        relative=p-p[:,0:1]
        score=relative.mean(0)-relative.std(0)
        score[0]=0.
        selected=int(np.argmax(score))
        return selected,dict(selected=selected,selected_common=selected==n-1,
            relative_scores=score.tolist(),predictions=p.tolist(),
            model_family='paired_contract_tree',hidden_truth_used=False,
            safety_certificate=False)
