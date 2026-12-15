"""Pair maneuver/default advisories at matching physical offsets.

Descriptor interpolation is a learned input only. The actual controller and
independent occupancy/queue verifier continue to use exact integrated paths.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .described_contract import described_options
from .joint_contract_actor_critic import JointContract, motion_context
from .precise_contract_context import OFFSETS, POINTS_PER_TIME, occupancy_context
from .relative_contract_effect import EVENTS
from .task_rescue_effect import EVENT_VALUES


PHYSICAL_OFFSETS = (1, 3, 5, 8, 10, 15, 20, 35)


def pack_raw(state, option, continuation=0.):
    """Keep exact raw reference geometry outside clipped network normalization."""
    state, option = np.asarray(state), np.asarray(option)
    default = state[..., -77:-2]
    speed = state[..., 76:77]
    version = np.broadcast_to(np.asarray(continuation, np.float32), state.shape[:-1])[..., None]
    extra = np.concatenate([default, speed, version], -1)
    if option.ndim == 3:
        extra = np.repeat(extra[:, None], option.shape[1], 1)
    elif len(extra) == 1:
        extra = np.repeat(extra, len(option), 0)
    return np.concatenate([option, extra], -1).astype(np.float32)


def interpolate(times, values, query):
    query = query[None].expand(len(times), -1).contiguous()
    upper = torch.searchsorted(times.contiguous(), query, right=True).clamp(1, times.shape[1] - 1)
    lower = upper - 1
    lo, hi = times.gather(1, lower), times.gather(1, upper)
    fraction = ((query - lo) / (hi - lo).clamp_min(1.)).clamp(0., 1.)
    lower_value = values.gather(1, lower[..., None].expand(-1, -1, values.shape[-1]))
    upper_value = values.gather(1, upper[..., None].expand(-1, -1, values.shape[-1]))
    return lower_value + fraction[..., None] * (upper_value - lower_value)


def timeline(raw, speed, query):
    # descriptor[54] stores len(controls)/47; path has one more state.
    horizon = (raw[:, 54] * 47.).round().clamp(1., 47.)
    pose_times = (horizon[:, None] * raw.new_tensor([0., 1., 2., 3., 4., 5., 6.])[None] / 6.).floor()
    initial = raw.new_zeros((len(raw), 1, 5))
    initial[:, 0, 2] = 1.
    initial[:, 0, 4] = speed
    poses = interpolate(pose_times, torch.cat([initial, raw[:, :30].reshape(-1, 6, 5)], 1), query)
    control_times = ((horizon[:, None] - 1.) * raw.new_tensor([0., 1., 2., 3., 4., 5.])[None] / 5.).floor()
    controls = interpolate(control_times, raw[:, 30:42].reshape(-1, 6, 2), query)
    margin_times = (horizon[:, None] * raw.new_tensor([0., 1., 2., 3., 4., 5.])[None] / 5.).floor()
    margins = interpolate(margin_times, raw[:, 63:75].reshape(-1, 6, 2), query)
    pose_valid = query[None] <= horizon[:, None]
    control_valid = query[None] < horizon[:, None]
    return torch.cat([poses * pose_valid[..., None], controls * control_valid[..., None],
        margins * pose_valid[..., None], pose_valid[..., None], control_valid[..., None]], -1)


def aligned_pair(raw, query):
    assert raw.shape[1] == 156
    candidate = timeline(raw[:, :79], raw[:, 154], query)
    default = timeline(raw[:, 79:154], raw[:, 154], query)
    pose = candidate[..., 9:10] * default[..., 9:10]
    control = candidate[..., 10:11] * default[..., 10:11]
    delta = candidate[..., :9] - default[..., :9]
    mask = torch.cat([pose.expand(-1, -1, 5), control.expand(-1, -1, 2), pose.expand(-1, -1, 2)], -1)
    difference = torch.cat([delta * mask, pose, control], -1)
    return torch.cat([candidate, default, difference], -1).flatten(1)


class AlignedContract(nn.Module):
    def __init__(self, state_dim=712, initial=None):
        super().__init__()
        self.base = JointContract(state_dim)
        if initial is not None:
            self.base.load_state_dict(initial)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.correction = nn.Sequential(nn.Linear(96 + len(PHYSICAL_OFFSETS) * 33 + 5, 128),
            nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 6))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.register_buffer('query', torch.tensor(PHYSICAL_OFFSETS, dtype=torch.float32))

    def forward(self, state, option, raw, points, paired=None):
        with torch.no_grad():
            base, _ = self.base(state, option, raw, points)
            source = self.base.state(state)
            if len(source) == 1 and len(raw) != 1:
                source = source.expand(len(raw), -1)
        if paired is None:
            paired = aligned_pair(raw, self.query)
        residual = self.correction(torch.cat([source, paired, raw[:, 75:79], raw[:, 155:156]], -1))
        return base + residual, residual


class Selector:
    def __init__(self, root, device='cpu', pessimism=.5, threshold=.02, risk_gate=False):
        checkpoint = torch.load(Path(root) / 'best.pt', map_location=device, weights_only=False)
        assert checkpoint['config']['architecture'] == 'time_aligned_relative_contract'
        self.norm, self.state_dim = checkpoint['normalization'], checkpoint['raw_state_dim']
        self.device, self.pessimism, self.threshold = device, pessimism, threshold
        self.env, self.models = None, []
        for weights in checkpoint['models']:
            model = AlignedContract(self.state_dim + 2).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim, np.float32), [])
        self.choose(np.zeros(self.state_dim, np.float32), [np.zeros(75, np.float32) for _ in range(6)])

    def bind(self, env):
        self.env = env

    @torch.inference_mode()
    def choose(self, state, descriptors):
        state = np.asarray(state, np.float32)
        assert state.shape == (self.state_dim,)
        raw = described_options(state, descriptors)[:len(descriptors) + 1]
        motion = np.zeros(2, np.float32) if self.env is None else motion_context(self.env)
        augmented = np.r_[state, motion][None]
        s = torch.as_tensor(np.clip((augmented - self.norm['state_mean']) / self.norm['state_scale'], -10, 10), device=self.device)
        a = torch.as_tensor(np.clip((raw - self.norm['option_mean']) / self.norm['option_scale'], -10, 10), device=self.device)
        continuation = float(getattr(self.env, 'ready_planner_enabled', False))
        r = torch.as_tensor(pack_raw(state[None], raw, continuation), device=self.device)
        points = np.zeros((len(OFFSETS), POINTS_PER_TIME, 3), np.float32) if self.env is None else occupancy_context(self.env)
        p = torch.as_tensor(points[None], device=self.device)
        paired = aligned_pair(r, self.models[0].query)
        event = torch.stack([model(s, a, r, p, paired)[0] for model in self.models])
        utilities = (event.softmax(-1) * event.new_tensor(EVENT_VALUES)).sum(-1)
        utilities[:, 0] = 0.
        score = utilities.mean(0) - self.pessimism * utilities.std(0, unbiased=False)
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        return choice, dict(selected=choice, relative_scores=score.cpu().tolist(),
            relative_event_probability=event.softmax(-1).mean(0).cpu().tolist(),
            relative_event_names=EVENTS, event_values=EVENT_VALUES,
            physical_offsets=list(PHYSICAL_OFFSETS), time_aligned_contract=True,
            interpolation_is_advisory=True, exact_safety_verifier_unchanged=True,
            ready_planner_continuation=bool(continuation),
            public_motion_context=motion.tolist(), hidden_truth_used=False, device=self.device)
