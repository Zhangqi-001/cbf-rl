"""Finite encoding of undefined static-route progress, shared by fit and use."""
import numpy as np
import torch

from .intervention_value import EffectEnsemble, load as legacy_load


ENCODING = 'undefined_route_progress_minus_one_v1'


def finite_descriptors(values):
    result = np.asarray(values, dtype=np.float32).copy()
    assert result.shape[-1] == 29
    other = np.concatenate([result[..., :23], result[..., 24:]], axis=-1)
    assert np.isfinite(other).all(), 'Unexpected nonfinite descriptor outside static-route progress'
    result[..., 23] = np.nan_to_num(result[..., 23], nan=-1., posinf=1., neginf=-1.)
    assert np.isfinite(result).all()
    return result


class FiniteEffectEnsemble(EffectEnsemble):
    def raw(self, x, d):
        # An unreachable route has inf-inf progress in the unchanged sampler.
        # -1 means no usable route-progress evidence; preserve every state.
        route = torch.nan_to_num(d[:, 23:24], nan=-1., posinf=1., neginf=-1.)
        return super().raw(x, torch.cat([d[:, :23], route, d[:, 24:]], dim=-1))

    @torch.inference_mode()
    def numpy_scores(self, x, descriptors):
        scores, heads = super().numpy_scores(x, finite_descriptors(descriptors))
        assert np.isfinite(scores).all() and np.isfinite(heads).all(), 'Nonfinite learned prediction'
        return scores, heads


def load(path, device='cuda'):
    q = torch.load(path, map_location=device, weights_only=False)
    if q.get('descriptor_encoding') != ENCODING:
        return legacy_load(path, device)
    assert q['format'] == 'optional_intervention_effect_v1'
    model = FiniteEffectEnsemble(q['variant'], q['members'], q['hidden']).to(device)
    model.load_state_dict(q['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval()
