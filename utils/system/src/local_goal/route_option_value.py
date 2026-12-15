"""Small paired outcome model for executable route options."""
from pathlib import Path
import numpy as np
import torch
from torch import nn


class OptionValue(nn.Module):
    def __init__(self, no_queue=False, no_task=False):
        super().__init__()
        self.no_queue, self.no_task = no_queue, no_task
        self.encoder = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.action_encoder = nn.Linear(14, 64)
        self.head = nn.Sequential(nn.Linear(64*2+14, 64), nn.SiLU(), nn.Linear(64, 7))

    def forward(self, x, descriptor):
        # Data are initialised from the reference controller. Current option
        # identity has no coverage at these paired states; exclude it in every
        # learned version rather than extrapolating an unseen source identity.
        descriptor = torch.cat([descriptor[:, :13], torch.zeros_like(descriptor[:, 13:])], 1)
        if self.no_queue:
            x = torch.cat([x[:, :72], torch.zeros_like(x[:, 72:])], 1)
            # Drop explicit predicted nominal/slew and past option source.
            descriptor = torch.cat([descriptor[:, :7], torch.zeros_like(descriptor[:, 7:11]),
                                    descriptor[:, 11:13], torch.zeros_like(descriptor[:, 13:])], 1)
        z = self.encoder(x)
        conditioned = z*self.action_encoder(descriptor).tanh()
        return self.head(torch.cat([z, conditioned, descriptor], 1))

    def predict(self, x, descriptor):
        raw = self(x, descriptor)
        return torch.cat([raw[:, :6].sigmoid(), 1.5*raw[:, 6:].tanh()], 1)


class OptionEnsemble(nn.Module):
    def __init__(self, no_queue=False, no_task=False, members=3):
        super().__init__()
        self.members = nn.ModuleList([OptionValue(no_queue, no_task) for _ in range(members)])
        self.no_queue, self.no_task = no_queue, no_task

    def predictions(self, x, descriptor):
        return torch.stack([m.predict(x, descriptor) for m in self.members])

    def option_scores(self, x, descriptor):
        # x: groups x 96; descriptor: groups x 3 x 14.
        count = x.shape[0]
        xx = x[:, None].expand(-1, 3, -1).reshape(-1, 96)
        pred = self.predictions(xx, descriptor.reshape(-1, 14)).reshape(len(self.members), count, 3, 7)
        if self.no_task:
            utility = -.5*(1-pred[..., 1])-.5*(1-pred[..., 2])-pred[..., 4]
        else:
            utility = pred[..., 6]
        advantages = utility-utility[:, :, :1]
        return advantages.mean(0)-.5*advantages.std(0, unbiased=False), pred

    @torch.inference_mode()
    def scores(self, x, descriptor):
        device = next(self.parameters()).device
        x = torch.as_tensor(x[None], dtype=torch.float32, device=device)
        d = torch.as_tensor(descriptor[None], dtype=torch.float32, device=device)
        return self.option_scores(x, d)[0][0].cpu().numpy()


def load(path, device='cpu'):
    data = torch.load(path, map_location=device, weights_only=False)
    assert data['format'] == 'route_options_v1'
    model = OptionEnsemble(data['no_queue'], data['no_task'], data['members']).to(device)
    model.load_state_dict(data['state_dict'])
    return model.eval()
