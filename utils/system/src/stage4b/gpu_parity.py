"""Compare eager/captured optimizer math with identical fixed reparameterization."""
import types
import torch
from .common import ROOT,setup,read,save
from .train import initialize
from .gpu_step import SACStep
from .value import RecourseValue

def fixed_log_prob(self, obs):
    mean, log_std, kwargs=self.get_action_dist_params(obs)
    # Identical nonzero reparameterization, isolated to this diagnostic process.
    gaussian=mean+log_std.exp()*self._fixed_noise
    action=gaussian.tanh()
    self.action_dist.proba_distribution(mean,log_std,**kwargs)
    return action,self.action_dist.log_prob(action,gaussian)

def main():
    setup(True);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.06)
    torch.distributions.Distribution.set_default_validate_args(False)
    cfg=read('configs/stage4b.json');out={}
    for variant in ['plain','qcrac']:
        eager,base=initialize(cfg,'cuda');graph,base2=initialize(cfg,'cuda')
        value=RecourseValue().cuda().eval() if variant=='qcrac' else None
        for m in [base,base2]:
            for p in m.actor.parameters():p.requires_grad_(False)
        if value:
            for p in value.parameters():p.requires_grad_(False)
        for m in [eager,graph]:
            m.actor._fixed_noise=torch.tensor([.37,-.29],device='cuda')
            m.actor.action_log_prob=types.MethodType(fixed_log_prob,m.actor)
        se=SACStep(eager,base,value,cfg);sg=SACStep(graph,base2,value,cfg)
        b=cfg['batch_size'];batch=[torch.randn(b,96,device='cuda')*.2,torch.randn(b,96,device='cuda')*.2,
            torch.randn(b,2,device='cuda').tanh(),torch.randn(b,1,device='cuda'),torch.full((b,1),.99,device='cuda')]
        sg.capture(batch)
        for opt in [eager.actor.optimizer,eager.critic.optimizer,eager.ent_coef_optimizer]:
            for group in opt.param_groups:group.update(capturable=True,foreach=True)
        checkpoints=[]
        for i in range(32):
            em=se.math(batch);gm=sg(batch)
            if i in [0,31]:
                error=max(float((v-graph.policy.state_dict()[k]).abs().max()) for k,v in eager.policy.state_dict().items())
                metrics=max(abs(float(em[k])-float(gm[k])) for k in em)
                checkpoints.append(dict(updates=i+1,maximum_parameter_error=error,maximum_metric_error=metrics,
                    entropy_error=float((eager.log_ent_coef-graph.log_ent_coef).abs().max())))
                assert error<2e-5 and metrics<2e-5,(variant,checkpoints)
        out[variant]=dict(passed=True,checkpoints=checkpoints)
    save(ROOT/'gpu_graph_parity.json',out);print(out,flush=True)

if __name__=='__main__':main()
