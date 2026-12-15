"""Array-only comparative forecast selector and its original execution hook."""
import numpy as np
import torch

from .contract_recourse import ContractRecourseEnv
from .path_effect import features
from .reference_effect import ReferenceEffect,geometry_features
from .reference_geometry import lawful_geometry


def load_model(path,device='cuda'):
    item = torch.load(path,map_location=device,weights_only=False)
    assert item['format']=='reference_effect_linear_v1'
    model = ReferenceEffect(item['prior'],item['variant']).to(device)
    model.load_state_dict(item['state_dict']);model.eval()
    return model


def global_noop_proof(checkpoints,decision):
    """A single constant member can veto every candidate in a min/max ensemble."""
    rows = []
    for path in checkpoints:
        model = load_model(path,'cpu')
        zero = bool((model.linear.weight==0).all() and (model.linear.bias==0).all())
        p = model.log_prior[1].exp()
        utility = float((p*(model.ds-model.dc)).sum())
        harm = float(p[model.dc==1].sum())
        veto = zero and (utility<=decision['minimum_advantage'] or
            harm>decision['maximum_added_contact_probability'])
        rows.append(dict(checkpoint=str(path),exact_zero_residual=zero,
            constant_utility_if_zero=utility,constant_added_contact_if_zero=harm,
            globally_vetoes_nonnoop=veto))
    return dict(members=rows,gate_cannot_accept_nonnoop=any(r['globally_vetoes_nonnoop'] for r in rows),
        reason='min utility <= any constant member utility; max contact >= any constant member contact',
        scope='uniform contract; all lawful feature values; fixed thresholds',
        physical_performance_measured=False)


class ReferenceSelector:
    def __init__(self,checkpoints,decision):
        self.models = [load_model(p) for p in checkpoints]
        self.decision = decision

    @torch.inference_mode()
    def __call__(self,x,descriptors,extra):
        d = descriptors['uniform']; n = len(d)
        assert len(extra)==n-1
        xx = torch.as_tensor(np.broadcast_to(x,(n,len(x))).copy(),device='cuda')
        aa = torch.as_tensor(d,device='cuda');bb = aa[:1].expand_as(aa)
        base,reverse,contract = features(xx,aa,bb)
        appended = np.concatenate([np.zeros_like(extra[:1]),extra])
        z = torch.cat([base,torch.as_tensor(appended,device='cuda')],-1)
        output = [m.distribution(z,reverse,contract) for m in self.models]
        utility = np.stack([o[0].cpu().numpy() for o in output])
        harm = np.stack([o[1].cpu().numpy() for o in output])
        # The explicit comparison with itself has exactly zero effect.
        utility[:,0] = 0.;harm[:,0] = 0.
        lower,upper = utility.min(0),harm.max(0)
        eligible = (lower>self.decision['minimum_advantage'])&(upper<=self.decision['maximum_added_contact_probability'])
        eligible[0] = False
        order = np.argsort(-np.where(eligible,lower,-np.inf),kind='stable')
        indices = [int(i) for i in order if eligible[i]][:self.decision['feasible_top_k']]
        return (indices[0] if indices else 0),'uniform',dict(rank_indices=indices,
            conservative_advantage=lower[indices].tolist(),added_contact_probability=upper[indices].tolist(),
            eligible_candidates=int(eligible.sum()),
            maximum_conservative_advantage=float(lower[1:].max()),
            minimum_predicted_added_contact=float(upper[1:].min()),
            ranking_uses_full_lawful_margins=True,reference_is_current_proposal=True,
            reference_is_realized_future=False,empirical_scores_not_certificates=True,
            persistent_certified=False)


class ReferenceContractEnv(ContractRecourseEnv):
    """Reuse exact finite-plan acceptance, revalidation and queue execution."""
    reference_selector = None

    def enter(self,selected,timing,executor_ok):
        if self.reference_selector is None:
            return super().enter(selected,timing,executor_ok)
        previous = self.contract_selector

        def select(x,d):
            packed = self.contract_packs[self.tick]
            arrays,metadata = lawful_geometry(self,selected,timing,packed)
            assert np.array_equal(arrays['x'],x)
            extra = geometry_features(packed,arrays,metadata,self.cfg)
            choice,contract,detail = self.reference_selector(x,d,extra)
            detail.update(reference_geometry_ms=metadata['total_feature_ms'],
                reference_available=metadata['available'])
            return choice,contract,detail

        self.contract_selector = select
        try:
            return super().enter(selected,timing,executor_ok)
        finally:
            self.contract_selector = previous
