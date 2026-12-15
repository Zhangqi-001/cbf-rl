"""Master One-Command Reproducible Build Pipeline for RT-ERCS Publication Suite.

Usage:
  python build_all_publication_assets.py           # Rebuilds Fig 1-9, Fig S1-S4, Tables I-V, and MP4 Demo Video from verified telemetry cache
  python build_all_publication_assets.py --extract # Re-extracts deterministic simulator telemetry cache first, then builds all assets
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent


def run_step(script_name: str, *args: str):
    p = THIS_DIR / script_name
    print(f"\n=== Running {script_name} ===", flush=True)
    subprocess.run([sys.executable, str(p), *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="Re-run deterministic rich simulator telemetry extraction before plotting.")
    ap.add_argument("--skip-video", action="store_true", help="Skip 1080p MP4 video rendering.")
    args = ap.parse_args()

    if args.extract:
        run_step("extract_rich_telemetry.py")
        run_step("extract_diverse_visual_data.py")
        source = THIS_DIR.parent / "system" / "reports" / "PUBLICATION_FIGURES_FINAL" / "source"
        run_step(str(source / "eval_v6_showcase.py"), "--extract-only")
    run_step("generate_main_fig1_to_fig4.py")
    run_step("generate_main_fig5_to_fig9.py")
    run_step("generate_supp_and_tables.py")
    if not args.skip_video:
        run_step("generate_demo_video.py")
    print("\nAll RT-ERCS publication figures, tables, and simulation video assets built successfully.", flush=True)


if __name__ == "__main__":
    main()
