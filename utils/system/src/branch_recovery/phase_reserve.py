"""Choose a checked motion with room to restart after the target's next turn."""
import numpy as np

from src.stage2b.motion import move_batch
from .observation_route import VisibilityConditionalFilter


class PhaseReserveFilter(VisibilityConditionalFilter):
    def rollouts(self,state,previous,unused=None):
        base,inputs=super().rollouts(state,previous,unused)
        if not len(self.legal_support.active) or self.approach is None:
            return base,inputs
        c=self.cfg
        ends=np.arange(0,self.stop_tick+1,3)
        x=np.empty((self.steps+1,len(ends),4))
        u=np.empty((self.steps,len(ends),2))
        x[0]=state
        last=previous
        rate=c["dt"]*np.array([c["a_rate"],c["k_rate"]])
        guide=self.approach[1]
        for k in range(self.steps):
            q=x[k]
            index=np.linalg.norm(q[:,None,:2]-guide[None],axis=2).argmin(1)
            delta=guide[np.minimum(index+4,len(guide)-1)]-q[:,:2]
            angle=np.arctan2(delta[:,1],delta[:,0])-q[:,2]
            acceleration=np.where(k<ends,2*(c["vmax"]-q[:,3]),c["amin"])
            target=np.c_[acceleration,2*np.sin(angle)/np.maximum(.5,np.linalg.norm(delta,axis=1))]
            u[k]=np.clip(target,np.maximum([c["amin"],-c["kmax"]],last-rate),
                         np.minimum([c["amax"],c["kmax"]],last+rate))
            x[k+1]=move_batch(q,u[k],c["dt"],c["vmax"])
            last=u[k]
        return np.concatenate((base,x),axis=1),np.concatenate((inputs,u),axis=1)

    def select(self,p,nominal):
        original,reason=super().select(p,nominal)
        belief=self.legal_support
        if not len(belief.active) or not belief.detected_ever:
            return original,reason
        tier=p["invariant_valid"] if p["invariant_valid"].any() else p["valid"]
        ids=np.flatnonzero(tier & np.isfinite(p["route"]))
        if not len(ids):
            return original,reason
        c=self.cfg
        n=c["target_period_steps"]
        end=p["path"][-1,ids,:2]
        later=belief.tick+self.steps
        # Cover every sample of the next motion-graph period, including the
        # switched successor union, before giving a resting endpoint priority.
        margin=self.static_margin(end)
        vt=c["target_grid"]*np.sqrt(2)/(n*c["dt"])
        disk=self.radius+c["target_radius"]+c["initial_cell_radius"]+c["safety_margin"]+vt*c["dt"]/2
        for tick in range(later+1,later+n+1):
            tree=self.occupancy.tree(tick)
            if tree is not None:
                margin=np.minimum(margin,tree.query(end)[0]-disk)
        durable=margin>=0.
        if durable.any():
            ids=ids[durable]
        else:
            # Do not let indefinite waiting win solely on an optimistic
            # reading. Rank only the already checked alternatives.
            return original,reason
        progress=np.linalg.norm(p["path"][12,ids,:2]-self.goal,axis=1)
        cost=p["route"][ids]+.35*progress+.025*p["tv"][ids]
        chosen=int(ids[np.argmin(cost)])
        return chosen,"invariant" if p["invariant_valid"][chosen] else "finite_only"
