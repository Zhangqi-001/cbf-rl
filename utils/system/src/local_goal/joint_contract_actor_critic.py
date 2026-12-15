"""A trainable source encoder and contract policy grounded in paired returns."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .described_contract import described_options
from .precise_contract_context import OFFSETS, POINTS_PER_TIME, occupancy_context
from .relative_contract_effect import EVENTS
from .task_rescue_effect import EVENT_VALUES


def motion_context(env):
    cfg = env.cfg
    period = cfg['target_period_steps']
    # These are the public transition law and its known clock phase, shared by
    # the physical simulator and occupancy predictor. No realized target state
    # or direction, route seed, future observation or future service is read.
    return np.asarray([cfg['target_grid'] * np.sqrt(2) / (period * cfg['dt']),
                       (env.belief.tick % period) / period], np.float32)


class JointContract(nn.Module):
    def __init__(self, state_dim, initial=None):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(state_dim, 128), nn.LayerNorm(128), nn.SiLU(),
                                   nn.Linear(128, 96), nn.SiLU())
        self.option = nn.Sequential(nn.Linear(79, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.point = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.support = nn.Sequential(nn.Linear(len(OFFSETS) * 33, 64), nn.SiLU())
        self.joint = nn.Sequential(nn.Linear(288 + 64 + 30 + 2, 128), nn.SiLU(),
                                   nn.Linear(128, 64), nn.SiLU())
        self.event = nn.Linear(64, 6)
        self.actor = nn.Linear(64, 1)
        self.register_buffer('time', torch.tensor(OFFSETS, dtype=torch.float32) / 46.)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        if initial is not None:
            with torch.no_grad():
                for name, parameter in self.state.named_parameters():
                    source = initial['state.' + name]
                    if name == '0.weight':
                        parameter.zero_()
                        parameter[:, :source.shape[1]].copy_(source)
                    else:
                        parameter.copy_(source)
                self.option.load_state_dict({name.removeprefix('option.'): value
                                             for name, value in initial.items() if name.startswith('option.')})
                self.joint[0].weight.zero_()
                self.joint[0].weight[:, :288].copy_(initial['joint.0.weight'])
                self.joint[0].bias.copy_(initial['joint.0.bias'])
                self.joint[2].weight.copy_(initial['joint.2.weight'])
                self.joint[2].bias.copy_(initial['joint.2.bias'])
                self.event.weight.copy_(initial['joint.4.weight'])
                self.event.bias.copy_(initial['joint.4.bias'])

    def forward(self, state, option, raw_option, points):
        mask = points[..., 2] > .5
        time = self.time[None, :, None, None].expand(len(points), -1, POINTS_PER_TIME, -1)
        encoded = self.point(torch.cat([points[..., :2], time], -1))
        encoded = encoded.masked_fill(~mask[..., None], -1e6).amax(2)
        encoded = torch.where(mask.any(2)[..., None], encoded, torch.zeros_like(encoded))
        pooled = torch.cat([encoded, mask.float().mean(2)[..., None]], -1).flatten(1)
        support = self.support(pooled)
        s, a = self.state(state), self.option(option)
        if len(support) == 1 and len(a) != 1:
            support = support.expand(len(a), -1)
        if len(s) == 1 and len(a) != 1:
            s = s.expand(len(a), -1)
        motion = state[:, -2:]
        if len(motion) == 1 and len(a) != 1:
            motion = motion.expand(len(a), -1)
        pose = raw_option[:, :30].reshape(-1, 6, 5)
        difference = points[:, :, :, None, :2] - pose[:, None, None, :, :2]
        distance = difference.square().sum(-1).clamp_min(1e-12).sqrt()
        distance = distance.masked_fill(~mask[..., None], 2.).amin(2).clamp_max(2.).flatten(1)
        hidden = self.joint(torch.cat([s, a, s * a, support, distance, motion], -1))
        # Default control is the initial policy. The learned head must earn a
        # preference through the real paired outcomes, rather than an index tie.
        logit = self.actor(hidden).squeeze(-1) + 2. * raw_option[:, 75]
        return self.event(hidden), logit


class Selector:
    def __init__(self, root, device='cpu', pessimism=.5, threshold=.02, risk_gate=False):
        self.device, self.pessimism, self.threshold = device, pessimism, threshold
        self.env = None
        checkpoint = torch.load(Path(root) / 'best.pt', map_location=device, weights_only=False)
        assert checkpoint['config']['architecture'] == 'joint_relative_contract_actor_critic'
        self.norm, self.state_dim = checkpoint['normalization'], checkpoint['raw_state_dim']
        self.models = []
        for weights in checkpoint['models']:
            model = JointContract(self.state_dim + 2).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim, np.float32), [])

    def bind(self, env):
        self.env = env

    @torch.inference_mode()
    def choose(self, state, descriptors):
        state = np.asarray(state, np.float32)
        assert state.shape == (self.state_dim,)
        raw = described_options(state, descriptors)[:len(descriptors) + 1]
        public = np.zeros(2, np.float32) if self.env is None else motion_context(self.env)
        augmented = np.r_[state, public][None]
        norm = self.norm
        s = torch.as_tensor(np.clip((augmented - norm['state_mean']) / norm['state_scale'], -10, 10),
                            device=self.device)
        a = torch.as_tensor(np.clip((raw - norm['option_mean']) / norm['option_scale'], -10, 10),
                            device=self.device)
        points = np.zeros((len(OFFSETS), POINTS_PER_TIME, 3), np.float32) if self.env is None else occupancy_context(self.env)
        p, r = torch.as_tensor(points[None], device=self.device), torch.as_tensor(raw, device=self.device)
        results = [model(s, a, r, p) for model in self.models]
        event, logits = [torch.stack([row[index] for row in results]) for index in [0, 1]]
        relative = logits - logits[:, :1]
        score = relative.mean(0) - self.pessimism * relative.std(0, unbiased=False)
        score[0] = 0.
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        predicted = (event.softmax(-1) * event.new_tensor(EVENT_VALUES)).sum(-1).mean(0)
        predicted[0] = 0.
        return choice, dict(selected=choice, relative_scores=score.cpu().tolist(),
            contract_policy_probability=logits.softmax(-1).mean(0).cpu().tolist(),
            relative_event_probability=event.softmax(-1).mean(0).cpu().tolist(),
            relative_event_names=EVENTS, critic_relative_utility=predicted.cpu().tolist(),
            public_motion_context=public.tolist(), joint_actor_critic=True,
            policy_score_kind='Relative actor logit with ensemble disagreement.',
            hidden_truth_used=False, device=self.device)
