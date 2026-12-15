"""Set-consistent marginals and joint transport projection of frozen scores."""
import numpy as np
import torch
from .symmetric_transition import SymmetricSelector
from .prefix_geometry_value import masked_inputs
from .conditional_takeover import normalize
from .fixed_world_transition import UTILITY,DELTA


class ConsistentSelector(SymmetricSelector):
    @torch.inference_mode()
    def predict(self,state,actions,static):
        n=len(actions);ai=np.repeat(np.arange(n),n);ri=np.tile(np.arange(n),n)
        x=np.broadcast_to(state,(n*n,503)).copy();x,a=masked_inputs(x,actions[ai],self.masking)
        _,r=masked_inputs(x,actions[ri],self.masking)
        # Only a is transformed by the first masking call; queue-masked x is
        # idempotent. Candidate masking is independent of source coordinates.
        x,a=normalize(x,a,self.norm);_,r=normalize(x,r,self.norm)
        z,f=self.model(torch.tensor(x,device=self.device),torch.tensor(a,device=self.device),torch.tensor(r,device=self.device))
        base=z.softmax(-1).reshape(n,n,4,4).cpu().numpy().astype(np.float64)
        raw_f=f.sigmoid().reshape(n,n,2).cpu().numpy()
        # Exclude diagonal identity queries: only the original static identity
        # was trained. Every outcome marginal must be shared across references.
        if n==1:q=base[0,0].sum(-1)[None]
        else:q=(base.sum(-1).sum(1)-base[np.arange(n),np.arange(n)].sum(-1))/(n-1)
        q=np.maximum(q,1e-12);q/=q.sum(-1,keepdims=True)
        joint=np.maximum(base,1e-12)
        for _ in range(64):
            joint*=q[:,None,:,None]/np.maximum(joint.sum(-1,keepdims=True),1e-30)
            joint*=q[None,:,None,:]/np.maximum(joint.sum(-2,keepdims=True),1e-30)
        for i in range(n):joint[i,i]=np.diag(q[i])
        error=max(float(abs(joint.sum(-1)-q[:,None,:]).max()),float(abs(joint.sum(-2)-q[None,:,:]).max()))
        swap=float(abs(joint-joint.transpose(1,0,3,2)).max())
        assert error<2e-5 and swap<2e-5,(error,swap)
        p=joint[:,static].reshape(n,16).astype(np.float32)
        finite=raw_f[:,static].copy();finite[:,1]=float(np.mean(raw_f[:,static,1]))
        means=(q@UTILITY)-(q[static]@UTILITY);harm=p[:,DELTA<0].sum(-1)
        scores=np.where(harm<.25,means,-1e6);scores[static]=0.
        self.last_diagnostic=dict(marginal_error=error,swap_error=swap,raw_reference_utility_range=float(np.ptp(base[:,static].sum(-2)@UTILITY)),
            projected_marginals=q,raw_joint=base,projected_joint=joint)
        return scores.astype(np.float32),p,finite
