"""SAC with a shared, adaptive trust constraint around the zero-residual prior."""
import torch
from torch.nn import functional as F
from stable_baselines3.common.utils import polyak_update
from src.stage4b.gpu_step import SACStep


class TrustStep(SACStep):
    def __init__(self,model,base,value,cfg):
        super().__init__(model,base,value,cfg)
        self.trust_multiplier=torch.tensor(.01,device=model.device)
        self.actor_gate=torch.tensor(0.,device=model.device)

    def math(self,batch):
        m,cfg=self.model,self.cfg
        x,nx,act,reward,discount=batch
        alpha=m.log_ent_coef.detach().exp()
        with torch.no_grad():
            na,nlog=m.actor.action_log_prob(nx)
            nq=torch.cat(m.critic_target(nx,na),1).min(1,keepdim=True)[0]-alpha*nlog.reshape(-1,1)
            target=reward+discount*nq
        critic_loss=.5*sum(F.mse_loss(q,target) for q in m.critic(x,act))
        m.critic.optimizer.zero_grad(set_to_none=True);critic_loss.backward();m.critic.optimizer.step()
        action,logp=m.actor.action_log_prob(x)
        q=torch.cat(m.critic(x,action),1).min(1)[0]
        deterministic=m.actor(x,deterministic=True)
        mean,log_std,_=m.actor.get_action_dist_params(x)
        # KL is measured before tanh against N(0,exp(-2)^2), the exact
        # initialized residual law. The invertible tanh preserves this KL.
        kl=.5*((mean.square()+torch.exp(2*log_std))/torch.exp(torch.full_like(log_std,-4.))-1-2*(log_std+2)).sum(1).mean()
        auxiliary=-self.value.score(x,deterministic).mean() if self.value else torch.zeros((),device=m.device)
        actor_loss=self.actor_gate*((alpha*logp-q).mean()+self.trust_multiplier.detach()*kl+cfg['recourse_weight']*auxiliary)
        m.actor.optimizer.zero_grad(set_to_none=True);actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(m.actor.parameters(),10);m.actor.optimizer.step()
        entropy_loss=-self.actor_gate*(m.log_ent_coef*(logp.detach()+m.target_entropy)).mean()
        m.ent_coef_optimizer.zero_grad(set_to_none=True);entropy_loss.backward();m.ent_coef_optimizer.step()
        with torch.no_grad():
            self.trust_multiplier.add_(self.actor_gate*.001*(kl.detach()-cfg['trust_target_kl'])).clamp_(.001,10.)
        polyak_update(m.critic.parameters(),m.critic_target.parameters(),m.tau)
        return dict(actor_loss=actor_loss.detach(),critic_loss=critic_loss.detach(),auxiliary_loss=auxiliary.detach(),
            behavior_mse=deterministic.detach().square().mean(),alpha=alpha.detach(),
            residual_kl=kl.detach(),trust_multiplier=self.trust_multiplier.detach(),actor_update_enabled=self.actor_gate.detach())

    def capture(self,batch):
        original=self.trust_multiplier.clone()
        super().capture(batch)
        self.trust_multiplier.copy_(original)
