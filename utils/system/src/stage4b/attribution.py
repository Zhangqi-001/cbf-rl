"""Check shared initialization and actual auxiliary Actor gradient on real data."""
from pathlib import Path
import numpy as np
from .common import ROOT,save,setup,sha

def main():
    setup();import torch
    from stable_baselines3 import SAC
    from .value import load_value
    torch.set_num_threads(1)
    plain=SAC.load(ROOT/'models/plain_sac_matched/initial_model.zip',device='cpu')
    joint=SAC.load(ROOT/'models/qcrac_sac/initial_model.zip',device='cpu')
    actor_equal=all(torch.equal(v,joint.actor.state_dict()[k]) for k,v in plain.actor.state_dict().items())
    critic_equal=all(torch.equal(v,joint.critic.state_dict()[k]) for k,v in plain.critic.state_dict().items())
    data=np.load(next((ROOT/'recourse_data').glob('shard_*.npz')));x=torch.as_tensor(data['x'][::6][:256])
    value=load_value(ROOT/'models/recourse/value.pt')
    for p in value.parameters():p.requires_grad_(False)
    action=joint.actor(x,deterministic=True);score=value.score(x,action)
    grads=torch.autograd.grad(-score.mean(),tuple(joint.actor.parameters()),allow_unused=True)
    norm=float(torch.sqrt(sum(g.square().sum() for g in grads if g is not None)))
    assert actor_equal and critic_equal and np.isfinite(norm) and norm>0
    save(ROOT/'actor_attribution_check.json',dict(initial_actors_identical=actor_equal,initial_critics_identical=critic_equal,
        real_states=len(x),auxiliary_actor_gradient_norm=norm,value_parameters_frozen=True,
        original_checkpoint='same Stage3A actor, zero additional queue columns',
        value_sha256=sha(ROOT/'models/recourse/value.pt'),environment_reward_changed=False))
    print({'initial_actors_identical':actor_equal,'initial_critics_identical':critic_equal,'auxiliary_gradient_norm':norm})
if __name__=='__main__':main()
