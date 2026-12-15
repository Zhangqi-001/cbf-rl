"""Small route-time conditional outcome models; outputs are not certificates."""
import numpy as np
import torch
from torch import nn

from .temporal_options import DIM


class TemporalValue(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.route_encoder = nn.Linear(14, 64)
        self.temporal_encoder = nn.Sequential(nn.Linear(DIM-14, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(64*2+14+32, 64), nn.SiLU(), nn.Linear(64, 7))

    def forward(self, x, d):
        if self.variant == 'no_queue':
            x = torch.cat([x[:, :72], torch.zeros_like(x[:, 72:])], 1)
            d = torch.cat([d[:, :7], torch.zeros_like(d[:, 7:11]), d[:, 11:13],
                           torch.zeros_like(d[:, 13:14]), d[:, 14:]], 1)
        temporal = d[:, 14:]
        if self.variant == 'no_temporal':
            temporal = torch.zeros_like(temporal)
        z = self.encoder(x)
        return self.head(torch.cat([z, z*self.route_encoder(d[:, :14]).tanh(),
                                    d[:, :14], self.temporal_encoder(temporal)], 1))

    def predict(self, x, d):
        raw = self(x, d)
        return torch.cat([raw[:, :6].sigmoid(), 1.5*raw[:, 6:].tanh()], 1)


class TemporalEnsemble(nn.Module):
    def __init__(self, variant, members=3):
        super().__init__()
        self.variant = variant
        self.members = nn.ModuleList([TemporalValue(variant) for _ in range(members)])

    def option_scores(self, x, d):
        n = len(x)
        xx = x[:, None].expand(-1, 3, -1).reshape(-1, 96)
        dd = d.reshape(-1, DIM)
        p = torch.stack([m.predict(xx, dd).reshape(n, 3, 7) for m in self.members])
        advantage = p[..., 6]-p[:, :, :1, 6]
        return advantage.mean(0)-.5*advantage.std(0, unbiased=False), p

    @torch.inference_mode()
    def scores(self, x, d):
        device = next(self.parameters()).device
        return self.option_scores(torch.as_tensor(x[None], dtype=torch.float32, device=device),
            torch.as_tensor(d[None], dtype=torch.float32, device=device))[0][0].cpu().numpy()


def load(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    assert ck['format'] == 'temporal_options_v1'
    model = TemporalEnsemble(ck['variant'], ck['members']).to(device)
    model.load_state_dict(ck['state_dict'])
    return model.eval()
