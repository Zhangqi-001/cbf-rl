"""Shared factual outcomes induce an exactly anchored contract advantage.

Both proposed and default contracts use the same outcome model. Physical-time
geometry and occupancy are advisory inputs; execution keeps its exact verifier.
"""
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .described_contract import described_options
from .joint_contract_actor_critic import JointContract, motion_context
from .precise_contract_context import OFFSETS, POINTS_PER_TIME, occupancy_context
from .time_aligned_contract import pack_raw, timeline, PHYSICAL_OFFSETS


CATEGORIES = ('success', 'contact', 'timeout', 'conservative', 'other')


class PairedOutcome(nn.Module):
    def __init__(self, state_dim=712, initial=None,return_head=False):
        super().__init__()
        base = JointContract(state_dim)
        if initial is not None:
            base.load_state_dict(initial)
        self.state = copy.deepcopy(base.state)
        self.option = copy.deepcopy(base.option)
        self.point = copy.deepcopy(base.point)
        self.support = copy.deepcopy(base.support)
        self.outcome = nn.Sequential(nn.Linear(288 + 64 + 8 * 11 + 5 * 3 + 1, 128),
            nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, len(CATEGORIES)))
        self.register_buffer('query', torch.tensor(PHYSICAL_OFFSETS, dtype=torch.float32))
        self.register_buffer('support_query', torch.tensor(OFFSETS, dtype=torch.float32))
        if return_head:self.install_return_head()

    def install_return_head(self):
        assert not hasattr(self,'return_outcome')
        self.return_outcome=copy.deepcopy(self.outcome)
        for p in self.parameters():p.requires_grad_(False)
        for p in self.return_outcome.parameters():p.requires_grad_(True)

    def contract_features(self, state, option, raw, points):
        mask = points[..., 2] > .5
        time = (self.support_query / 46.)[None, :, None, None].expand(len(points), -1, POINTS_PER_TIME, -1)
        encoded = self.point(torch.cat([points[..., :2], time], -1))
        encoded = encoded.masked_fill(~mask[..., None], -1e6).amax(2)
        encoded = torch.where(mask.any(2)[..., None], encoded, torch.zeros_like(encoded))
        support = self.support(torch.cat([encoded, mask.float().mean(2)[..., None]], -1).flatten(1))
        source, action = self.state(state), self.option(option)
        if len(source) == 1 and len(raw) != 1:
            source = source.expand(len(raw), -1)
            support = support.expand(len(raw), -1)
        # Compare a contract with occupancy at the SAME physical offset, rather
        # than every relative-horizon pose against every occupancy time slice.
        physical = timeline(raw[:, :79], raw[:, 154], self.query)
        at_support = timeline(raw[:, :79], raw[:, 154], self.support_query)
        distance = (points[..., :2] - at_support[:, :, None, :2]).square().sum(-1).clamp_min(1e-12).sqrt()
        nearest = distance.masked_fill(~mask, 2.).amin(2).clamp_max(2.)
        present = mask.any(2).expand(len(raw), -1)
        valid = at_support[..., 9]
        occupancy = torch.stack([nearest * valid, present.float() * valid, valid], -1).flatten(1)
        return torch.cat([source,action,source*action,support,
            physical.flatten(1),occupancy,raw[:,155:156]],-1)

    def outcome_logits(self, features, raw):
        original=self.outcome(features)
        if not hasattr(self,'return_outcome'):
            return original
        # Versions 0..3 are the retained controller protocols. The conditional
        # observation-return controller is a distinct known regime, not an
        # ordinal extrapolation from version 3 to arbitrary code revisions.
        conditional=(raw[:,155]>=4.)[:,None]
        semantic=features.clone();semantic[:,-1]=3.
        return torch.where(conditional,self.return_outcome(semantic),original)

    def forward(self, state, option, raw, points):
        return self.outcome_logits(self.contract_features(state, option, raw, points), raw)


def outcome_model(state_dim, config):
    if config.get('anticipatory_yield_head', False):
        from .anticipatory_yield_value import AnticipatoryYieldOutcome
        return AnticipatoryYieldOutcome(state_dim)
    if config.get('coupled_return_head',False):
        from .coupled_return_value import CoupledReturnOutcome
        return CoupledReturnOutcome(state_dim)
    if config.get('observed_duration_head',False):
        from .observed_duration_value import ObservedDurationOutcome
        return ObservedDurationOutcome(state_dim)
    if config.get('observed_contract_head',False):
        from .observed_contract_value import ObservedOutcome
        return ObservedOutcome(state_dim)
    if config.get('contract_duration_head', False):
        from .contract_duration_value import DurationOutcome
        return DurationOutcome(state_dim)
    return PairedOutcome(state_dim, return_head=config.get('contract_return_head', False))


def relative_scores(probability, pessimism=.5, contact_penalty=5., conservative_penalty=0.):
    """No gain for reducing contact alone; successful continuation must improve."""
    delta = probability - probability[..., :1, :]
    utility = (delta[..., 0] - contact_penalty * delta[..., 1].clamp_min(0.) -
        conservative_penalty * delta[..., 3].clamp_min(0.))
    return utility.mean(0) - pessimism * utility.std(0, unbiased=False), delta


class Selector:
    def __init__(self, root, device='cpu', pessimism=.5, threshold=.02, risk_gate=False):
        checkpoint = torch.load(Path(root) / 'best.pt', map_location=device, weights_only=False)
        assert checkpoint['config']['architecture'] == 'shared_paired_contract_outcomes'
        self.device, self.pessimism, self.threshold = device, pessimism, threshold
        self.norm, self.state_dim = checkpoint['normalization'], checkpoint['raw_state_dim']
        self.config = checkpoint['config']
        self.env, self.models = None, []
        for weights in checkpoint['models']:
            model = outcome_model(self.state_dim + 2, self.config).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim, np.float32), [])

    def bind(self, env):
        self.env = env

    @torch.inference_mode()
    def choose(self, state, descriptors):
        state = np.asarray(state, np.float32)
        version = float(getattr(self.env, 'contract_version_override',
            2. if getattr(self.env, 'execution_default_enabled', False) else
            float(getattr(self.env, 'ready_planner_enabled', False))))
        execution_version = version
        trigger = getattr(self.env, 'current_reserve_trigger', None)
        anticipatory = bool(
            self.config.get('anticipatory_yield_head', False) and
            execution_version == self.config.get('anticipatory_execution_protocol', 29) and
            isinstance(trigger, dict) and trigger.get('anticipation_only', False))
        coupled = bool(self.config.get('coupled_return_head',False) and
            getattr(self.env,'goal_program_moving_renewal',False) and
            (4. <= version < 40. or version >= 53.))
        if coupled:
            state = state.copy()
            state[self.config['coupled_clock_feature_removed']] = self.norm['state_mean'][
                self.config['coupled_clock_feature_removed']]
            version = 54.
        if anticipatory:
            version = float(self.config.get('anticipatory_head_protocol', 58))
        raw_option = described_options(state, descriptors)[:len(descriptors) + 1]
        public = np.zeros(2, np.float32) if self.env is None else motion_context(self.env)
        state_input = np.r_[state, public][None]
        norm = self.norm
        s = torch.as_tensor(np.clip((state_input - norm['state_mean']) / norm['state_scale'], -10, 10), device=self.device)
        a = torch.as_tensor(np.clip((raw_option - norm['option_mean']) / norm['option_scale'], -10, 10), device=self.device)
        raw = torch.as_tensor(pack_raw(state[None], raw_option, version), device=self.device)
        points = np.zeros((len(OFFSETS), POINTS_PER_TIME, 3), np.float32) if self.env is None else occupancy_context(self.env)
        points = torch.as_tensor(points[None], device=self.device)
        duration_detail = {}
        if self.config.get('contract_duration_head', False) and (4. <= version < 40. or
                (version >= 40. and self.config.get('observed_duration_head',False))):
            from .contract_duration_value import duration_scores
            predictions = [model.joint_outputs(s, a, raw, points) for model in self.models]
            probability = torch.stack([logits.softmax(-1) for logits, _ in predictions])
            duration = torch.stack([value for _, value in predictions])
            score, delta = duration_scores(probability, duration, self.config, self.pessimism)
            duration_detail = dict(predicted_remaining_seconds=(35. * duration.mean(0)).cpu().tolist(),
                paired_duration_gain_seconds=(35. * (duration[:, :1] - duration).mean(0)).cpu().tolist(),
                contract_duration_value=True, observed_duration_value=version >= 40.)
            if version == 42.:
                # This protocol improves an already committed continuation.
                # The same reliable-pair criterion used for time value must
                # also hold for admission; a relative score cannot overrule it.
                reliable=(probability[...,0]>=self.config.get('duration_success_floor',.95)) & (
                    probability[...,1]<=self.config.get('duration_contact_ceiling',.01))
                eligible=reliable.all(0) & reliable[:,:1].all(0)
                eligible[0]=True
                score=score.masked_fill(~eligible,-1e6)
                duration_detail['committed_reliable_pair_eligible']=eligible.cpu().tolist()
                duration_detail['predicted_success_gate_not_safety_certificate']=True
        else:
            probability = torch.stack([model(s, a, raw, points).softmax(-1) for model in self.models])
            conservative_cost = getattr(self.env, 'observed_terminal_risk_cost', 0.) if version >= 40. else 0.
            score, delta = relative_scores(probability, self.pessimism,
                conservative_penalty=conservative_cost)
            if conservative_cost:
                duration_detail.update(positive_conservative_failure_cost=conservative_cost,
                    terminal_risk_probability_is_advisory=True)
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        return choice, dict(selected=choice, relative_scores=score.cpu().tolist(),
            outcome_probability=probability.mean(0).cpu().tolist(), outcome_names=CATEGORIES,
            paired_outcome_difference=delta.mean(0).cpu().tolist(), shared_outcome_model=True,
            zero_default_advantage=True, same_physical_time_occupancy=True,
            ready_planner_continuation=bool(version), public_motion_context=public.tolist(),
            continuation_contract_version=version,
            execution_contract_version=execution_version,
            coupled_return_after_moving_goal_policy=coupled,
            anticipatory_yield_value_head=anticipatory,
            value_contract_version=version,
            hidden_truth_used=False, interpolation_is_advisory=True, device=self.device, **duration_detail)
