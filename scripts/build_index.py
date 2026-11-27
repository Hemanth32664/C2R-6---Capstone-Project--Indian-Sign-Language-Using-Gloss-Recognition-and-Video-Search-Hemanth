"""Build the video-to-video search index: embed every library clip with the recognition model and
store the vectors in FAISS (or the NumPy fallback).

    python scripts/build_index.py --model-dir data/models/transformer_signer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ml import config  # noqa: E402
from ml.data.dataset import load_features, load_videos  # noqa: E402
from ml.inference.predict import Recognizer  # noqa: E402
from search.faiss_index import VectorIndex  # noqa: E402
from search.search import segment_id  # noqa: E402


def best_model_dir() -> Path:
    """Pick the signer-disjoint (or official-split) bundle with the highest validation top-1 accuracy."""
    best, best_acc = None, -1.0
    for m in config.MODELS_DIR.glob("*/metrics.json"):
        d = json.loads(m.read_text())
        if d.get("split_mode") not in ("signer", "official"):
            continue
        if d["val"]["top1_accuracy"] > best_acc:
            best, best_acc = m.parent, d["val"]["top1_accuracy"]
    if best is None:
        raise SystemExit("No trained model found. Run scripts/train.py first.")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", default=str(config.INDEX_DIR / "video"))
    args = ap.parse_args()
    model_dir = Path(args.model_dir) if args.model_dir else best_model_dir()
    rec = Recognizer(model_dir)
    df = load_videos()
    df = df[df["landmark_path"].notna()].reset_index(drop=True)
    X = load_features(df)
    emb = np.concatenate([rec.embed(X[i:i + 256]) for i in range(0, len(X), 256)])
    ids = [segment_id(r) for r in df.to_dict("records")]
    index = VectorIndex(emb.shape[1])
    index.add(emb, ids)
    index.save(args.out)
    (Path(args.out) / "model.json").write_text(json.dumps({"model_dir": str(model_dir), "model": rec.version}))
    print(f"Indexed {len(ids)} clips with {rec.version} (dim={emb.shape[1]}, backend={index.backend}) -> {args.out}")


if __name__ == "__main__":
    main()
