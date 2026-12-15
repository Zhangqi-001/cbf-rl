# -*- coding: utf-8 -*-
"""Rebuild All 9 Main Figures, 4 Supplementary Figures, and 5 Core Tables from Verified Logs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
SYS_ROOT = PKG_ROOT / "utils" / "system"
PLOT_SRC = SYS_ROOT / "reports" / "PUBLICATION_FIGURES_FINAL" / "source"
PUB_OUT = SYS_ROOT / "reports" / "PUBLICATION_FIGURES_FINAL"
DST_FIG = PKG_ROOT / "logs" / "results" / "figures"


def main() -> None:
    env = {**os.environ, "PYTHONPATH": str(SYS_ROOT)}
    for script in ("generate_main_fig1_to_fig4.py", "generate_main_fig5_to_fig9.py", "generate_supp_and_tables.py"):
        rc = subprocess.call([sys.executable, str(PLOT_SRC / script)], cwd=str(SYS_ROOT), env=env)
        if rc != 0:
            raise SystemExit(rc)

    for sub in ("main", "supplementary"):
        for fp in (PUB_OUT / "figures" / sub).glob("*"):
            (DST_FIG / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(fp), str(DST_FIG / sub / fp.name))
    for tp in (PUB_OUT / "tables").glob("*"):
        (DST_FIG / "tables").mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(tp), str(DST_FIG / "tables" / tp.name))
    print(f"[OK] Rebuilt all publication figures and tables into: {DST_FIG}")


if __name__ == "__main__":
    main()
