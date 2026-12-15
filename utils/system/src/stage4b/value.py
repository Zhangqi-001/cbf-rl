import torch
from torch import nn

class RecourseValue(nn.Module):
    def __init__(self,no_queue=False):
        super().__init__();self.no_queue=no_queue
        self.state=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.action=nn.Linear(2,256)
        self.head=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,4))
    def forward(self,x,a):
        if self.no_queue:
            x=x.clone();x[:,72:87]=0;x[:,90:95]=0
        z=self.state(x);scale,bias=self.action(a).chunk(2,-1)
        return self.head(z*(1+.2*torch.tanh(scale))+.2*bias)
    def predict_heads(self,x,a):
        out=self(x,a);return torch.cat([out[:,:3].sigmoid(),out[:,3:].tanh()],-1)
    def score(self,x,a,no_task=False):
        y=self.predict_heads(x,a)
        safety=y[:,0]*(.4*y[:,1]+.6*y[:,2])
        return .4*safety if no_task else .4*safety+1.2*y[:,3]

def load_value(path,device='cpu'):
    blob=torch.load(path,map_location=device,weights_only=False)
    model=RecourseValue(blob.get('no_queue',False)).to(device);model.load_state_dict(blob['state_dict']);model.eval()
    return model
