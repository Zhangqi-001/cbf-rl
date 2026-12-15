"""Rank lawful plans with a frozen low-dimensional effect model."""
import numpy as np
import torch

from .path_effect import PathEffect


class PathEffectSelector:
    def __init__(self,checkpoints,decision):
        self.models=[];self.decision=decision
        for path in checkpoints:
            item=torch.load(path,map_location='cuda',weights_only=False)
            assert item['format']=='path_effect_linear_v1'
            model=PathEffect(item['prior'],item['variant']).cuda()
            model.load_state_dict(item['state_dict']);model.eval()
            self.models.append(model)

    @torch.inference_mode()
    def __call__(self,x,descriptors):
        d=descriptors['uniform']
        xx=torch.as_tensor(np.broadcast_to(x,(len(d),len(x))).copy(),device='cuda')
        aa=torch.as_tensor(d,device='cuda');bb=aa[:1].expand_as(aa)
        output=[m.distribution(xx,aa,bb) for m in self.models]
        utility=np.stack([o[0].cpu().numpy() for o in output])
        harm=np.stack([o[1].cpu().numpy() for o in output])
        lower,upper=utility.min(0),harm.max(0)
        eligible=(lower>self.decision['minimum_advantage'])&(upper<=self.decision['maximum_added_contact_probability'])
        eligible[0]=False
        order=np.argsort(-np.where(eligible,lower,-np.inf),kind='stable')
        indices=[int(i) for i in order if eligible[i]][:self.decision['feasible_top_k']]
        return (indices[0] if indices else 0),'uniform',dict(rank_indices=indices,
            conservative_advantage=lower[indices].tolist(),added_contact_probability=upper[indices].tolist(),
            eligible_candidates=int(eligible.sum()),
            positive_advantage_candidates=int((lower[1:]>self.decision['minimum_advantage']).sum()),
            contact_gate_pass_candidates=int((upper[1:]<=self.decision['maximum_added_contact_probability']).sum()),
            maximum_conservative_advantage=float(lower[1:].max()),
            minimum_predicted_added_contact=float(upper[1:].min()),
            ranking_uses_exact_margins=False,radial_headroom_is_not_collision_distance=True,
            empirical_scores_not_certificates=True,persistent_certified=False)


def global_noop_proof(checkpoints,decision):
    zero=[];utilities=[];harms=[]
    for path in checkpoints:
        item=torch.load(path,map_location='cpu',weights_only=False)
        model=PathEffect(item['prior'],item['variant']);model.load_state_dict(item['state_dict'])
        zero.append(bool((model.linear.weight==0).all() and (model.linear.bias==0).all()))
        p=model.log_prior[0 if item['variant']=='no_contract' else 1].exp()
        utilities.append(float((p*(model.ds-model.dc)).sum()))
        harms.append(float(p[model.dc==1].sum()))
    impossible=min(utilities)<=decision['minimum_advantage'] or max(harms)>decision['maximum_added_contact_probability']
    return dict(all_members_exact_zero_residual=all(zero),constant_member_utilities=utilities,
        constant_member_added_contact_scores=harms,
        gate_cannot_accept_nonnoop=bool(all(zero) and impossible),
        scope='algebraic identity of the uniform selector at fixed thresholds',
        physical_performance_measured=False)
