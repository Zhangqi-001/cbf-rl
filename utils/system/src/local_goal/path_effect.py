"""Small paired-effect model with lawful path/observation interactions.

Radial scan/support summaries below are predictive covariates. They are not
collision distances, full occupancy checks or a replacement for FinitePlan.
"""
import numpy as np
import torch
from torch import nn

from .decision_consequence import QUEUE_STATE
from .static_pair_model import SUCCESS_DELTA, CONTACT_DELTA


BASE_NAMES = ['route_delta_missing', 'uniform_contract', 'prefix_speed', 'prefix_curvature',
    'suffix_speed', 'suffix_curvature', 'duration', 'prefix_route_progress',
    'terminal_route_progress', 'travel', 'first_acceleration', 'first_curvature',
    'prefix_forward', 'prefix_lateral', 'prefix_heading_sin', 'prefix_heading_cos',
    'terminal_forward', 'terminal_lateral', 'terminal_heading_sin',
    'terminal_heading_cos', 'mean_sample_speed', 'sampled_heading_variation']
STATE_NAMES = ['ego_speed', 'goal_range', 'route_distance', 'belief_phase',
    'previous_backup_failure', 'mean_support_risk', 'maximum_support_risk',
    'recent_speed_change', 'recent_support_change']
ALIGN_NAMES = ['prefix_waypoint_projection', 'terminal_waypoint_projection',
    'terminal_waypoint_lateral', 'terminal_heading_alignment',
    'minimum_scan_radial_headroom', 'mean_scan_radial_headroom',
    'terminal_scan_radial_headroom', 'minimum_support_radial_headroom',
    'mean_support_radial_headroom', 'terminal_support_radial_headroom']
QUEUE_NAMES = ['committed_acceleration', 'committed_curvature',
    'committed_next_speed', 'pending_time', 'command_age', 'scheduled',
    'acceleration_change_after_commitment', 'curvature_change_after_commitment']
INTERACTION_NAMES = ['support_headroom_times_travel',
    'scan_headroom_times_curvature', 'commitment_curvature_times_lateral',
    'ego_speed_times_prefix_curvature', 'contract_times_progress',
    'contract_times_travel', 'contract_times_support_headroom']
FEATURE_NAMES = BASE_NAMES + STATE_NAMES + ALIGN_NAMES + QUEUE_NAMES + INTERACTION_NAMES


def features(x, a, b, variant='aligned'):
    """Canonical maneuver-vs-no-op features, before directional reversal."""
    assert x.shape[-1] == 391 and a.shape[-1] == b.shape[-1] == 64
    reverse = a[..., 0] > b[..., 0]
    d = torch.where(reverse[..., None], b, a)
    contract = d[..., 4].long()
    if variant == 'no_contract':
        d = d.clone(); d[..., 4] = 0
    if variant == 'no_queue':
        x = x.clone()
        x[..., QUEUE_STATE] = 0
    samples = d[..., 15:].reshape(*d.shape[:-1], 7, 7)
    xy = samples[..., :2]
    angle = torch.atan2(xy[..., 1], xy[..., 0])
    radial = .4 * xy.square().sum(-1).sqrt()  # 4 m descriptor / 10 m sensor
    ray = torch.floor((angle + torch.pi) * (32 / (2*torch.pi)) + .5).long() % 32
    sector = torch.floor((angle + torch.pi) * (12 / (2*torch.pi))).long() % 12
    scan = torch.stack([x[..., :32].gather(-1, (ray+offset) % 32)
        for offset in [-1, 0, 1]], -1).min(-1).values
    support = 1 - x[..., 32:44].gather(-1, sector)
    scan_gap, support_gap = scan-radial, support-radial
    wp = x[..., 59:61]
    wp = wp / wp.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    projection = (xy * wp[..., None, :]).sum(-1)
    lateral = xy[..., 1]*wp[..., None, 0] - xy[..., 0]*wp[..., None, 1]
    heading = torch.atan2(samples[..., 2], samples[..., 3])
    change = heading[..., 1:]-heading[..., :-1]
    variation = torch.atan2(change.sin(), change.cos()).abs().sum(-1)/torch.pi
    mask = x[..., 192]
    state = torch.stack([x[..., 48], x[..., 51], x[..., 61], x[..., 58],
        x[..., 57], x[..., 32:44].mean(-1), x[..., 32:44].max(-1).values,
        mask*(x[..., 48]-x[..., 144]),
        mask*(x[..., 32:44]-x[..., 128:140]).abs().mean(-1)], -1)
    base = torch.cat([d[..., 1:2], d[..., 4:15], samples[..., 2, :4],
        samples[..., -1, :4], samples[..., 4].mean(-1, keepdim=True), variation[..., None]], -1)
    aligned = torch.stack([projection[..., 2], projection[..., -1], lateral[..., -1],
        samples[..., -1, 3]*wp[..., 0]+samples[..., -1, 2]*wp[..., 1],
        scan_gap.min(-1).values, scan_gap.mean(-1), scan_gap[..., -1],
        support_gap.min(-1).values, support_gap.mean(-1), support_gap[..., -1]], -1)
    queue = torch.stack([x[..., 72], x[..., 73], x[..., 78], x[..., 88], x[..., 83],
        x[..., 95], d[..., 13]-x[..., 72], d[..., 14]-x[..., 73]], -1)
    interactions = torch.stack([support_gap.min(-1).values*d[..., 12],
        scan_gap.min(-1).values*d[..., 6].abs(), x[..., 73]*samples[..., 2, 1],
        x[..., 48]*d[..., 6], d[..., 4]*d[..., 11], d[..., 4]*d[..., 12],
        d[..., 4]*support_gap.min(-1).values], -1)
    if variant == 'no_queue':
        queue = torch.zeros_like(queue)
        interactions = interactions.clone(); interactions[..., 2] = 0
    if variant == 'descriptor_only':
        state = torch.zeros_like(state); aligned = torch.zeros_like(aligned)
        queue = torch.zeros_like(queue); interactions = torch.zeros_like(interactions)
    result = torch.cat([base, state, aligned, queue, interactions], -1)
    assert result.shape[-1] == len(FEATURE_NAMES)
    return result, reverse, contract


class PathEffect(nn.Module):
    def __init__(self, prior, variant='aligned'):
        super().__init__()
        self.variant = variant
        self.register_buffer('log_prior', torch.as_tensor(prior, dtype=torch.float32).log())
        self.register_buffer('mean', torch.zeros(len(FEATURE_NAMES)))
        self.register_buffer('std', torch.ones(len(FEATURE_NAMES)))
        self.register_buffer('ds', torch.as_tensor(SUCCESS_DELTA))
        self.register_buffer('dc', torch.as_tensor(CONTACT_DELTA))
        self.linear = nn.Linear(len(FEATURE_NAMES), 8)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, x, a, b):
        z, reverse, contract = features(x, a, b, self.variant)
        if self.variant == 'no_contract':
            contract = torch.zeros_like(contract)
        residual = self.linear(((z-self.mean)/self.std).clamp(-6, 6))
        logits = self.log_prior[contract] + residual[..., :7]
        logits = torch.where(reverse[..., None], logits.flip(-1), logits)
        tail = .45 * residual[..., 7].tanh()
        tail = torch.where(reverse, -tail, tail)
        return logits, tail, residual[..., :7]

    def distribution(self, x, a, b):
        logits, tail, _ = self(x, a, b)
        p = logits.softmax(-1)
        same = (a == b).all(-1)
        neutral = torch.zeros_like(p); neutral[..., 3] = 1
        p = torch.where(same[..., None], neutral, p)
        tail = torch.where(same, torch.zeros_like(tail), tail)
        return (p*(self.ds-self.dc)).sum(-1)+tail, p[..., self.dc == 1].sum(-1), p, tail
