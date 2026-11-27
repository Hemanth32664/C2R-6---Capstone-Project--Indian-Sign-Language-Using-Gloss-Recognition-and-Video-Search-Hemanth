"""Train gloss-recognition models.

    python scripts/train.py --model transformer --epochs 80
    python scripts/train.py --all                # logreg + lstm + transformer (+ comparison table)
    python scripts/train.py --model logreg --split-mode random   # leaky split, for NT-1 comparison only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import config  # noqa: E402
from ml.models.factory import MODEL_NAMES  # noqa: E402
from ml.training.train import train  # noqa: E402


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_NAMES, default="transformer")
    ap.add_argument("--all", action="store_true", help="train logreg, lstm and transformer")
    ap.add_argument("--videos-csv", default=None)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--split-mode", choices=["signer", "official", "random"], default="signer",
                    help="signer: signer-disjoint split column; official: the dataset's own split (INCLUDE); "
                         "random: leaky comparison only")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    models = ["logreg", "lstm", "transformer"] if args.all else [args.model]
    if not torch_available():
        skipped = [m for m in models if m != "logreg"]
        if skipped:
            print(f"[train] PyTorch not installed -> skipping {skipped}. Install with: pip install torch")
        models = [m for m in models if m == "logreg"]
    results = {}
    for m in models:
        results[m] = train(m, args.videos_csv, run_name=args.run_name if not args.all else None, epochs=args.epochs,
                           batch_size=args.batch_size, lr=args.lr, seed=args.seed, split_mode=args.split_mode)
    print(json.dumps({m: r["test"] for m, r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
