"""Physical geometry correction with a frozen execution-mode forecaster."""
import torch
from torch import nn
from src.local_goal.execution_successor import ExecutionMixture


class RelativeSuccessor(nn.Module):
    def __init__(self, base_state):
        super().__init__()
        self.base=ExecutionMixture()
        self.base.load_state_dict(base_state)
        self.base.requires_grad_(False)
        self.correction=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,30))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self,state,action,prior):
        with torch.no_grad():
            s,a,p=self.base.state(state),self.base.action(action),self.base.context(prior)
            h=self.base.joint(torch.cat([s,a,s*a,p],-1))
            mode=self.base.mode(h)
            residual=self.base.residual(h).reshape(-1,6,17)
        geometry=residual[:,:,:5]+self.correction(h).reshape(-1,6,5)
        return mode,torch.cat([geometry,residual[:,:,5:]],-1)


def physical_geometry(residual,proposed,vmax):
    """Common world coordinates: x/3,y/3,cos(theta),sin(theta),v/3.

    Candidate-local residuals must be transformed before pair subtraction.
    """
    c,s=proposed[:,2].cos(),proposed[:,2].sin()
    x=proposed[:,0]/3+c*residual[:,0]-s*residual[:,1]
    y=proposed[:,1]/3+s*residual[:,0]+c*residual[:,1]
    angle=proposed[:,2]+torch.atan2(residual[:,3],1+residual[:,2])
    speed=(proposed[:,3]+3*residual[:,4]).clamp(0,vmax)/3
    return torch.stack([x,y,angle.cos(),angle.sin(),speed],-1)
