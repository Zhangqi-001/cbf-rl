"""Render the eval_v6 branch 1/2 demo from verified telemetry."""

import sys
from pathlib import Path


source = Path(__file__).resolve().parents[1] / "system" / "reports" / "PUBLICATION_FIGURES_FINAL" / "source"
sys.path.insert(0, str(source))

from eval_v6_showcase import build_video


if __name__ == "__main__":
    build_video()
