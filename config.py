# -*- coding: utf-8 -*-
"""Unified Configuration Entry Point for RT-ERCS Final Reproducible Package."""

from __future__ import annotations

import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SYSTEM_ROOT = PACKAGE_ROOT / "utils" / "system"
DATA_DIR = PACKAGE_ROOT / "data"
MODELS_DIR = PACKAGE_ROOT / "models"
LOGS_DIR = PACKAGE_ROOT / "logs"
RESULTS_DIR = LOGS_DIR / "results"

LOCKED_CONFIG_PATH = SYSTEM_ROOT / "configs" / "final_ercs_rl.json"
AT_ANCHOR_CONFIG_PATH = SYSTEM_ROOT / "configs" / "final_at_lah_sbg_rl_k4.json"

CHECKPOINTS = {
    "rt_ercs_rl": MODELS_DIR / "rt_ercs_rl.pt",
    "lah_sbg_sup": MODELS_DIR / "anchors" / "lah_sbg_sup.pt",
    "rt_ercs_sc_pdo_rl": MODELS_DIR / "ablations" / "rt_ercs_sc_pdo_rl.pt",
    "rt_ercs_init": MODELS_DIR / "ablations" / "rt_ercs_init.pt",
    "ercs_rl_phase3": MODELS_DIR / "baselines" / "ercs_rl_phase3.pt",
    "rcs_smdp_rl": MODELS_DIR / "baselines" / "rcs_smdp_rl.pt",
    "cs_smdp_rl": MODELS_DIR / "baselines" / "cs_smdp_rl.pt",
    "at_lah_sbg_rl": MODELS_DIR / "baselines" / "at_lah_sbg_rl.pt",
}


def load_locked_config() -> dict:
    """Load the frozen RT-ERCS dual-configuration protocol specification."""
    return json.loads(LOCKED_CONFIG_PATH.read_text(encoding="utf-8"))
