"""Prior-residual ranking before the unchanged exact finite-plan checks."""
import numpy as np
import torch

from .replay_residual import ResidualPair


class CoverageSelector:
    def __init__(self, checkpoints, decision):
        self.models=[]
        for path in checkpoints:
            data=torch.load(path,map_location='cuda',weights_only=False)
            assert data['format']=='replay_residual_pair_v1'
            model=ResidualPair(data['prior'],data['variant']).cuda()
            model.load_state_dict(data['state_dict']);model.eval()
            self.models.append(model)
        self.decision=decision

    @torch.inference_mode()
    def __call__(self,x,descriptors):
        d=descriptors['uniform']
        xx=torch.as_tensor(np.broadcast_to(x,(len(d),len(x))).copy(),device='cuda')
        aa=torch.as_tensor(d,device='cuda');bb=aa[:1].expand_as(aa)
        output=[m.distribution(xx,aa,bb) for m in self.models]
        utility=np.stack([o[0].cpu().numpy() for o in output])
        harm=np.stack([o[1].cpu().numpy() for o in output])
        lower=utility.min(0);upper=harm.max(0)
        eligible=(lower>self.decision['minimum_advantage'])&(upper<=self.decision['maximum_added_contact_probability'])
        eligible[0]=False
        order=np.argsort(-np.where(eligible,lower,-np.inf),kind='stable')
        indices=[int(i) for i in order if eligible[i]][:self.decision['feasible_top_k']]
        return (indices[0] if indices else 0),'uniform',dict(rank_indices=indices,
            expected_advantage=utility.mean(0)[indices].tolist(),conservative_advantage=lower[indices].tolist(),
            added_contact_probability=upper[indices].tolist(),eligible_candidates=int(eligible.sum()),
            positive_advantage_candidates=int((lower[1:]>self.decision['minimum_advantage']).sum()),
            contact_gate_pass_candidates=int((upper[1:]<=self.decision['maximum_added_contact_probability']).sum()),
            maximum_conservative_advantage=float(lower[1:].max()),minimum_predicted_added_contact=float(upper[1:].min()),
            ranking_uses_exact_margins=False,auxiliary_feasibility_score_used=False,
            persistent_certified=False)


def global_noop_proof(checkpoints, decision):
    """A selected zero residual has a constant distribution for any lawful input.

    This proves selector behavior under the fixed uniform contract, not a
    general model's safety or measured outcome on an unexecuted scenario.
    """
    utility=[];harm=[];zero=[]
    for path in checkpoints:
        data=torch.load(path,map_location='cpu',weights_only=False)
        weights=data['state_dict']
        exact=bool((weights['pair.2.weight']==0).all() and (weights['pair.2.bias']==0).all())
        zero.append(exact)
        model=ResidualPair(data['prior'],data['variant'])
        model.load_state_dict(weights)
        contract=0 if data['variant']=='no_contract' else 1
        p=model.log_prior[contract].exp()
        utility.append(float((p*(model.ds-model.dc)).sum()))
        harm.append(float(p[model.dc==1].sum()))
    impossible=(min(utility)<=decision['minimum_advantage'] or
        max(harm)>decision['maximum_added_contact_probability'])
    return dict(all_members_exact_zero_residual=all(zero),constant_member_utilities=utility,
        constant_member_added_contact_scores=harm,gate_cannot_accept_nonnoop=bool(all(zero) and impossible),
        contract='uniform',physical_performance_measured=False,
        scope='algebraic selector identity under unchanged common exogenous scheduling')
