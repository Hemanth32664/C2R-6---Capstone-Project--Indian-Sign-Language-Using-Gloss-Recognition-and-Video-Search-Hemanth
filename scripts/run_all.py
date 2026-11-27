"""Run the whole pipeline end to end and verify it.

    python scripts/run_all.py --synthetic          # no downloads: synthetic landmarks (pipeline check only)
    python scripts/run_all.py                      # uses your prepared data/metadata/videos.csv
    python scripts/run_all.py --epochs 80          # longer deep-model training

Steps: data -> train (logreg + LSTM + Transformer if PyTorch is installed) -> leaky-split experiment (NT-1)
-> video index -> search-weight tuning + evaluation tables/figures -> tests.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args: str) -> None:
    print(f"\n$ {' '.join(args)}", flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="(re)generate the synthetic dataset first")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    if args.synthetic or not (ROOT / "data/metadata/videos.csv").exists():
        run("scripts/make_synthetic_data.py")
    run("scripts/train.py", "--all", "--epochs", str(args.epochs))
    run("scripts/train.py", "--model", "logreg", "--split-mode", "random")
    run("scripts/build_index.py")
    run("scripts/evaluate.py")
    if not args.skip_tests:
        try:
            import pytest  # noqa: F401
            run("-m", "pytest", "-q")
        except ImportError:
            run("tests/run_tests.py")
    print("\nAll steps finished. Start the app with:  uvicorn backend.main:app --port 8000")


if __name__ == "__main__":
    main()
