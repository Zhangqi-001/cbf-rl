# -*- coding: utf-8 -*-
"""CLI Entry Point for Formal Unseen `eval_v6` & Paired `80.0 ms` Physical Wall-Clock Evaluation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
SYS_ROOT = PKG_ROOT / "utils" / "system"
SCRIPT = str(SYS_ROOT / "tools" / "eval_final_ercs.py")


def main() -> None:
    env = {**os.environ, "PYTHONPATH": str(SYS_ROOT)}
    argv = list(sys.argv[1:])
    if "--suite" in argv:
        idx = argv.index("--suite")
        if idx + 1 < len(argv) and argv[idx + 1] == "all":
            rest = argv[:idx] + argv[idx + 2:]
            for st in ("u1_v6", "w1_wall"):
                rc = subprocess.call([sys.executable, SCRIPT, "--suite", st, *rest], cwd=str(SYS_ROOT), env=env)
                if rc != 0:
                    raise SystemExit(rc)
            raise SystemExit(0)
    raise SystemExit(subprocess.call([sys.executable, SCRIPT, *argv], cwd=str(SYS_ROOT), env=env))


if __name__ == "__main__":
    main()
