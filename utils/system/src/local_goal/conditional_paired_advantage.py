"""Direct conditional outcome changes for execution-matched full contracts."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .full_window_recovery import Selector as TeacherSelector
from .paired_contract_outcome import CATEGORIES


class PairedAdvantage(nn.Module):
    def __init__(self, feature_dim=456):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * feature_dim, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, len(CATEGORIES)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, default, candidate):
        if len(default) == 1 and len(candidate) != 1:
            default = default.expand(len(candidate), -1)
        difference = candidate - default
        value = self.net(torch.cat([default, difference], -1))
        anchored = self.net(torch.cat([default, torch.zeros_like(difference)], -1))
        return (value - anchored).tanh()


def scores(delta, pessimism=.5):
    utility = delta[..., 0] - 5. * delta[..., 1].clamp_min(0.)
    lower = utility.mean(0) - pessimism * utility.std(0, unbiased=False)
    lower[0] = 0.
    return lower


class Selector(TeacherSelector):
    def __init__(self, root, device="cpu", pessimism=.5, threshold=.02, risk_gate=False):
        super().__init__(root, device, pessimism, threshold, risk_gate)
        checkpoint = torch.load(
            Path(root) / "best.pt", map_location=device, weights_only=False)
        self.paired_models = []
        if not self.config.get("conditional_paired_advantage", False):
            return
        for encoder, weights in zip(
                self.models, checkpoint["paired_models"], strict=True):
            model = PairedAdvantage(encoder.outcome[0].in_features).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.paired_models.append(model)

    @torch.inference_mode()
    def choose(self, state, descriptors):
        active = bool(
            self.env is not None and self.config.get("conditional_paired_advantage", False)
            and self.env.belief.detected_ever
            and getattr(self.env, "contract_version_override", 0.) >= 53.
            and not getattr(self.env, "_full_window_contract_consumed", False))
        if not active:
            return super().choose(state, descriptors)
        from .described_contract import described_options
        from .joint_contract_actor_critic import motion_context
        from .precise_contract_context import occupancy_context
        from .time_aligned_contract import pack_raw

        state = np.asarray(state, np.float32).copy()
        state[629] = self.norm["state_mean"][629]
        raw_option = described_options(state, descriptors)[:len(descriptors) + 1]
        augmented = np.r_[state, motion_context(self.env)][None]
        source = torch.as_tensor(np.clip(
            (augmented - self.norm["state_mean"]) / self.norm["state_scale"], -10, 10),
            device=self.device)
        option = torch.as_tensor(np.clip(
            (raw_option - self.norm["option_mean"]) / self.norm["option_scale"], -10, 10),
            device=self.device)
        raw = torch.as_tensor(pack_raw(state[None], raw_option, 61.), device=self.device)
        points = torch.as_tensor(occupancy_context(self.env)[None], device=self.device)
        predictions = []
        for encoder, model in zip(self.models, self.paired_models, strict=True):
            features = encoder.contract_features(source, option, raw, points)
            features[..., -1] = 3.
            predictions.append(model(features[:1], features))
        delta = torch.stack(predictions)
        score = scores(delta, self.pessimism)
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        assert torch.equal(delta[:, 0], torch.zeros_like(delta[:, 0]))
        return choice, dict(
            selected=choice, relative_scores=score.cpu().tolist(),
            paired_outcome_difference=delta.mean(0).cpu().tolist(),
            paired_outcome_member_difference=delta.cpu().tolist(),
            outcome_names=CATEGORIES,
            conditional_paired_advantage=True,
            direct_change_prediction_without_independent_marginal_subtraction=True,
            exactly_zero_default_advantage=True,
            corrected_observed_execution_contract=True,
            learned_prediction_is_advisory=True,
            execution_contract_version=float(self.env.contract_version_override),
            value_contract_version=61., hidden_truth_used=False,
            device=self.device)


def worker(*args, **kwargs):
    from . import full_window_recovery as full
    from .prepared_default_window import transformed_worker
    return transformed_worker(
        transform=full.transform,
        bindings={"Selector": Selector,
                  "_prepare_window_bank": full.prepare_bank,
                  "_select_window_bank": full.select_bank})(*args, **kwargs)


def node_budget_worker(*args, **kwargs):
    from . import nonholonomic_task_path
    from .isolated_clock_replay import zero_wrapper_clock
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    return worker(*args, **kwargs)


def install():
    from . import full_window_recovery as full
    from . import parallel_contract_adviser as adviser, isolated_clock_replay as clocks
    scripted = adviser.adviser_worker is clocks.node_budget_adviser_worker
    full.install()
    adviser.adviser_worker = node_budget_worker if scripted else worker
