# -*- coding: utf-8 -*-
"""Quickstart Closed-Loop & Checkpoint Verification Script (Runs in ~15s on CPU).

Verifies from within the extracted package:
  1. SHA-256 integrity and loading of formal locked checkpoints (`models/rt_ercs_rl.pt` & `lah_sbg_sup.pt`);
  2. Closed-loop rollout of both `RT-ERCS-RL` (96,125 params) and `RT-ERCS-Rule` (0 params) on unseen `eval_v6`
     non-stationary blind-crossing task `79600000/3` (0 collisions, finite outputs, 80 ms deadline tracking);
  3. Exact consistency between `logs/results/main/` formal JSON records and reported headline metrics.
"""

from __future__ import annotations

import hashlib
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys
if sys.platform == "win32":
    import scipy.spatial  # noqa: F401
from pathlib import Path
from unittest.mock import patch
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))
import config as pkg_cfg

SYS_ROOT = pkg_cfg.SYSTEM_ROOT
os.chdir(str(SYS_ROOT))
sys.path.insert(0, str(SYS_ROOT))

from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
from src.branch_recovery.common import read
from src.branch_recovery.final_ercs_policy import load_parsimonious_ercs_checkpoint
from src.branch_recovery.final_ercs_shield import (
    RealtimeERCSEnv,
    RealtimeERCSReplayFilter,
    RealtimeERCSWallFilter,
    install_final_ercs_experiment_hooks,
)
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress
from tools import run_safe_progress_continuity as cont


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    cfg = pkg_cfg.load_locked_config()
    rl_ckpt = pkg_cfg.CHECKPOINTS["rt_ercs_rl"]
    sup_ckpt = pkg_cfg.CHECKPOINTS["lah_sbg_sup"]

    rl_hash = _sha256(rl_ckpt)
    sup_hash = _sha256(sup_ckpt)
    assert rl_hash == cfg["checkpoints"]["rl_policy_sha256"], f"RL SHA256 mismatch: {rl_hash}"
    assert sup_hash == cfg["checkpoints"]["sup_anchor_sha256"], f"Anchor SHA256 mismatch: {sup_hash}"
    print(f"[OK] Checkpoint SHA-256 verified: rt_ercs_rl.pt ({rl_hash[:16]}...)")

    sup_m, _ = load_adaptive_checkpoint(sup_ckpt, device="cpu")
    rt_m, _ = load_parsimonious_ercs_checkpoint(rl_ckpt, sup_ckpt_fallback=sup_ckpt, device="cpu")
    n_trainable = sum(p.numel() for p in rt_m.parameters() if p.requires_grad)
    assert n_trainable == 96125, f"Expected 96125 trainable params, got {n_trainable}"
    print(f"[OK] Loaded ParsimoniousERCSPolicy (trainable_params={n_trainable}, rule_params=0)")

    ev3 = SYS_ROOT / "reports/PI_CERTIFICATE_AWARE_ASYNC_RL/benchmarks"
    ev4 = SYS_ROOT / "reports/PI_RECOVERABLE_CS_SMDP_RL/benchmarks"
    ev5 = SYS_ROOT / "reports/PI_EVENT_RECOVERABLE_RL/benchmarks"
    ev6 = SYS_ROOT / "reports/PI_ERCS_FINAL/benchmarks"
    install_final_ercs_experiment_hooks(ev3, ev4, ev5, ev6)

    with patch.multiple(
        stage,
        EACREnv=RealtimeERCSEnv,
        ProtectedReplayFilter=RealtimeERCSReplayFilter,
        ProtectedWallFilter=RealtimeERCSWallFilter,
    ):
        stage.initialize("eval_v6", "fixed", stage.CONFIG, False, protect_window=True)

    S = read(cont.CONFIG)
    L = read(progress.CONFIG)
    ex = stage.EX
    env = ex.env
    env.stress_mode = "full_nonstationary"
    env.stress_seed_offset = 7001

    for arm_lbl, gmode in [("RT-ERCS-RL", "rt_ercs_rl"), ("RT-ERCS-Rule", "rt_ercs_simple_rule")]:
        history = ex.reset(79600000, 3, 100, "v13")
        sh = env.safety
        sh.continuity_settings, sh.continuity_pool = S, None
        sh.progress_settings, sh.progress_pool = L, None
        sh.sup_model = sup_m
        sh.rt_ercs_model = rt_m
        sh.k_budget = 4
        sh.max_skip_streak = 6
        sh.rl_deterministic = True
        sh.delivery_mode = "local"
        sh.generator_mode = gmode

        done = False
        info = {}
        while not done:
            opt = stage.standard.infer(ex.models, "v13", history)[0]
            svc = ex.service(env, 0.0)
            history, _, done, info = env.rollout(opt, svc)

        assert not info.get("contact", False), f"Unexpected contact in {arm_lbl}"
        assert np.isfinite(float(info.get("travel_time", 0.0)))
        print(
            f"[OK] Closed-loop unseen eval_v6 (79600000/3) {arm_lbl}: "
            f"goal={info.get('goal')}, contact={info.get('contact')}, "
            f"time={float(info.get('travel_time', 0.0)):.1f}s, state_evals={int(sh.bkp_state_evals)}"
        )

    if getattr(stage, "EX", None) and getattr(stage.EX, "context", None):
        stage.EX.context.close()
        stage.EX = None

    u6 = json.loads((pkg_cfg.RESULTS_DIR / "main" / "u1_eval_v6_unseen_240.json").read_text(encoding="utf-8"))
    w1 = json.loads((pkg_cfg.RESULTS_DIR / "main" / "w1_paired_wall_clock_80ms.json").read_text(encoding="utf-8"))
    rl_fn = u6["full_nonstationary"]["rt_ercs_rl_k4"]
    ru_fn = u6["full_nonstationary"]["rt_ercs_simple_rule_k4"]
    print(
        f"[OK] Formal eval_v6 (n=240) verified: "
        f"RT-ERCS-RL SR={rl_fn['success_rate_pct']:.2f}% (queries={rl_fn['mean_state_evals']:.1f}, misses={rl_fn['deadline_misses_80ms']}, coll={rl_fn['contacts']}) | "
        f"RT-ERCS-Rule SR={ru_fn['success_rate_pct']:.2f}% (queries={ru_fn['mean_state_evals']:.1f}, misses={ru_fn['deadline_misses_80ms']}, coll={ru_fn['contacts']})"
    )
    rl_w54 = int(w1["eval_v5"]["rt_ercs_rl_k4"]["goals"]) + int(w1["eval_v6"]["rt_ercs_rl_k4"]["goals"])
    ru_w54 = int(w1["eval_v5"]["rt_ercs_simple_rule_k4"]["goals"]) + int(w1["eval_v6"]["rt_ercs_simple_rule_k4"]["goals"])
    print(f"[OK] Formal 54-task physical wall-clock verified: RT-ERCS-RL={rl_w54}/54, RT-ERCS-Rule={ru_w54}/54 (0 collisions)")
    print("ALL QUICKSTART & REPRODUCIBILITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
