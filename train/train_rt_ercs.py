# -*- coding: utf-8 -*-
"""CLI Entry Point for Controlled RT-ERCS-RL Training (`train_fit` -> `train_val` Selection)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
SYS_ROOT = PKG_ROOT / "utils" / "system"


def main() -> None:
    cmd = [sys.executable, str(SYS_ROOT / "tools" / "train_final_ercs.py"), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd, cwd=str(SYS_ROOT), env={**os.environ, "PYTHONPATH": str(SYS_ROOT)}))


if __name__ == "__main__":
    main()
