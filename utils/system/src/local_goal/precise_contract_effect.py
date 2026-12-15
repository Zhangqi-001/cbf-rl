"""Metric occupancy/action interactions correcting a frozen paired-effect critic."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .current_recourse_value import Value
from .described_contract import described_options
from .precise_contract_context import OFFSETS, POINTS_PER_TIME, occupancy_context
from .relative_contract_effect import EVENTS
from .task_rescue_effect import effects


CONTEXT_INDICES = (72, 73, 76, 77, 78, 621, 622, 624, 625, 629, 630, 632)


class PreciseEffect(nn.Module):
    def __init__(self, state_dim, base_weights=None):
        super().__init__()
        self.base = Value(state_dim, 79, outputs=6)
        if base_weights is not None:
            self.base.load_state_dict(base_weights)
        self.base.requires_grad_(False)
        self.point = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.support = nn.Sequential(nn.Linear(len(OFFSETS) * 33, 64), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(79, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.correction = nn.Sequential(nn.Linear(64 * 3 + 30 + len(CONTEXT_INDICES) + 6, 96),
                                        nn.SiLU(), nn.Linear(96, 6))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.register_buffer('time', torch.tensor(OFFSETS, dtype=torch.float32) / 46.)

    def forward(self, state, option, raw_option, points):
        mask = points[..., 2] > .5
        time = self.time[None, :, None, None].expand(len(points), -1, POINTS_PER_TIME, -1)
        encoded = self.point(torch.cat([points[..., :2], time], -1))
        encoded = encoded.masked_fill(~mask[..., None], -1e6).amax(2)
        encoded = torch.where(mask.any(2)[..., None], encoded, torch.zeros_like(encoded))
        summary = torch.cat([encoded, mask.float().mean(2)[..., None]], -1).flatten(1)
        support, action = self.support(summary), self.action(option)
        if len(support) == 1 and len(state) != 1:
            support = support.expand(len(state), -1)
        # Both point sets and proposed vehicle poses use the same source body
        # frame and10m scale. Retain all5x6 time/pose distances as metric inputs;
        # the network learns their relevance to each explicit handoff contract.
        pose = raw_option[:, :30].reshape(-1, 6, 5)
        difference = points[:, :, :, None, :2] - pose[:, None, None, :, :2]
        distance = difference.square().sum(-1).clamp_min(1e-12).sqrt()
        distance = distance.masked_fill(~mask[..., None], 2.).amin(2).clamp_max(2.).flatten(1)
        base = self.base(state, option)
        residual = self.correction(torch.cat([support, action, support * action,
                                              distance, state[:, CONTEXT_INDICES], base], -1))
        return base + residual


class Selector:
    def __init__(self, root, device='cpu', pessimism=.5, threshold=.02, risk_gate=False):
        self.device, self.pessimism, self.threshold = device, pessimism, threshold
        self.env = None
        checkpoint = torch.load(Path(root) / 'best.pt', map_location=device, weights_only=False)
        self.normalization, self.state_dim = checkpoint['normalization'], checkpoint['state_dim']
        self.models = []
        for weights in checkpoint['models']:
            model = PreciseEffect(self.state_dim).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim, np.float32), [])

    def bind(self, env):
        self.env = env

    def option_array(self, state, descriptors):
        return described_options(state, descriptors)

    @torch.inference_mode()
    def choose(self, state, descriptors):
        raw = self.option_array(state, descriptors)
        states = np.repeat(np.asarray(state, np.float32)[None], len(raw), axis=0)
        norm = self.normalization
        s = torch.as_tensor(np.clip((states - norm['state_mean']) / norm['state_scale'], -10, 10), device=self.device)
        a = torch.as_tensor(np.clip((raw - norm['option_mean']) / norm['option_scale'], -10, 10), device=self.device)
        points = np.zeros((len(OFFSETS), POINTS_PER_TIME, 3), np.float32) if self.env is None else occupancy_context(self.env)
        p = torch.as_tensor(points[None], device=self.device)
        raw = torch.as_tensor(raw, device=self.device)
        predictions = torch.stack([model(s, a, raw, p) for model in self.models])
        score = effects(predictions, self.pessimism)
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        return choice, dict(selected=choice, relative_scores=score.cpu().tolist(),
                            relative_event_probability=predictions.softmax(-1).mean(0).cpu().tolist(),
                            relative_event_names=EVENTS,
                            source_point_count=points[..., 2].sum(1).astype(int).tolist(),
                            metric_source_context=True, device=self.device, hidden_truth_used=False)
