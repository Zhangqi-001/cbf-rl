"""Relative short-prefix value conditioned on received controller memory."""
import torch
from torch import nn


class ContextAdvantage(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(234, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(64, hidden), nn.Tanh())
        self.joint = nn.Sequential(nn.Linear(3*hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 4))
        self.baseline = nn.Linear(hidden, 1)

    def raw(self, state, candidate):
        action = self.action(candidate)
        return self.joint(torch.cat([state, action, state*action], -1))

    def forward(self, state, candidate, noop):
        state = self.state(state)
        proposed, original = self.raw(state, candidate), self.raw(state, noop)
        advantage = proposed[:, 0]-original[:, 0]
        return self.baseline(state)[:, 0], torch.cat([advantage[:, None], proposed[:, 1:]], -1)
