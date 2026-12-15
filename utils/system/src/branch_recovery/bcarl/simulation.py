"""Shared simulation and policy adapters for the stage-three experiments."""

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.research_v2.scenes import installed, load_split
from src.branch_recovery import evaluate as original
from src.branch_recovery.common import config, read, setup, sha
from src.branch_recovery.grounded_env import GroundedRecoveryEnv
from src.branch_recovery.position_support import PositionSupport
from tools.run_returnflow_recovery import CHECKPOINT, FIXED


CONFIG = Path("configs/branch_recovery_stage3_core.json")
SAC = Path("results/branch_recovery_20261118/train_sac_stdio_200k/step_00200005.pt")
OUTPUT = Path("reports/PI_STAGE3_CORE")
DELAY_INDEX = 100


def checked_bank(safety):
    pack = safety.pack
    if pack is None:
        return 0, 0, 0.
    finite = (pack["valid"] & pack["static_valid"] & (pack["margin"] >= 0.)
              & (pack["path"][safety.stop_tick:, :, 3] == 0.).all(axis=0)
              & (pack["controls"][-1, :, 0] <= 0.))
    progress = safety.navigator.distance(pack["path"][0, :1, :2])[0] - pack["route"]
    moving = finite & pack["moving"] & np.isfinite(progress) & (progress > 0.)
    return int(finite.sum()), int(moving.sum()), float(progress[moving].max()) if moving.any() else 0.


def signed_reserve(safety):
    """Distance to a checked stop and a forward stop in the existing bank."""
    pack = safety.pack
    if pack is None:
        return -2., -2.
    rest = (pack["static_valid"] & (pack["path"][safety.stop_tick:, :, 3] == 0.).all(axis=0)
            & (pack["controls"][-1, :, 0] <= 0.))
    gain = safety.navigator.distance(pack["path"][0, :1, :2])[0] - pack["route"]
    forward = rest & pack["moving"] & np.isfinite(gain) & (gain >= .25)
    stop = pack["margin"][rest].max(initial=-2.)
    exit_ = np.minimum(pack["margin"][forward], gain[forward] - .25).max(initial=-2.)
    return float(stop), float(exit_)


class ResearchEnv(GroundedRecoveryEnv):
    """Add measurements after dispatch, with no influence on selection."""

    def reset(self, **options):
        self.boundaries = []
        self.applied_inputs = []
        self.reserves = []
        return super().reset(**options)

    def advance(self):
        misses = self.executor_misses
        result = super().advance()
        on_time = misses == self.executor_misses
        stop, movers, progress = checked_bank(self.safety)
        self.boundaries.append((self.tick, stop, movers, progress, on_time))
        self.applied_inputs.append(result[-1]["executed_action"])
        if self.cfg.get("probe_signed_reserve"):
            self.reserves.append(signed_reserve(self.safety))
        return result


class Experiment:
    def __init__(self, split, clock="fixed", candidates=None):
        import torch

        setup()
        self.split = load_split(split)
        self.context = ExitStack()
        self.registry = self.context.enter_context(installed(self.split))
        self.context.enter_context(patch("src.stage3a.env.HiddenOccupancy", PositionSupport))
        self.cfg = dict(config(), _scene_initialized=True, retained_backup=True,
                        checked_startup_hold=True, deadline_prefix_backup=True)
        torch.set_num_threads(1)
        candidates = dict(candidates or {})
        standard = {"v13": str(CHECKPOINT)}
        if "sac" in candidates:
            standard["sac"] = str(SAC)
        self.models, anchor = original.load_policies(self.cfg, standard)
        self.settings = read(CONFIG)
        self.env = ResearchEnv(dict(self.cfg, **anchor["v13"], kinematic_route=True,
                                    forward_escape=True), split="validation")
        self.env.service_replay = dict(FIXED) if clock == "fixed" else None
        self.learned = {}
        for method, source in candidates.items():
            if method == "sac":
                continue
            from .learning import Selector

            checkpoint = torch.load(source, map_location="cpu", weights_only=True)
            if checkpoint["mode_bank"] != self.settings["mode_bank"] or checkpoint["v13_sha256"] != sha(CHECKPOINT):
                raise ValueError("Candidate uses a different action bank or frozen encoder.")
            selector = Selector(self.settings, self.env.cfg)
            selector.load_state_dict(checkpoint["actor"])
            self.learned[method] = selector.eval()

    def close(self):
        self.context.close()

    def proposal_bank(self, history):
        base, _ = original.infer(self.models, "v13", history)
        return np.vstack((base, self.settings["mode_bank"])).astype(np.float32)

    def choose(self, name, history):
        import torch

        started = perf_counter()
        selected = 0
        with torch.inference_mode():
            if name in self.models:
                action, _ = original.infer(self.models, name, history)
            else:
                tensor = torch.as_tensor(history[None])
                encoder = self.models["v13"].encoder
                feature = self.learned[name].features(encoder, tensor)
                selected = int(self.learned[name](feature, tensor).argmax())
                bank = self.proposal_bank(history)
                action = bank[selected]
        service = 1000. * (perf_counter() - started)
        if self.env.service_replay is not None:
            service = self.env.service_replay["policy_ms"]
        return action, selected, service


def frozen_receipt():
    weights = read("results/branch_recovery_20261118/v13_frozen_evaluation/protocol.json")["weight_sha256"]
    assert sha(CHECKPOINT) == weights["candidate"]
    assert sha(config()["frozen_checkpoint"]) == weights["frozen_sac"]
    return dict(v13=weights["candidate"], navigation_anchor=weights["frozen_sac"], plain_sac=sha(SAC))
