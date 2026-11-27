"""Train a recognition model that works with a desk webcam (waist-up view), not only full-body videos.

Why: INCLUDE signers stand in full view. At a webcam the legs are off-screen, so MediaPipe guesses them and the
original models fail: on 11 INCLUDE test videos cropped waist-up, transformer_official recognised 0/11 and
gave the Sign-guide signs a median 0.4% of its probability (full view: 9/11, 99%). Live webcam windows logged
the same 0.1-1.7%.

How:
  1. extract  - MediaPipe landmarks (raw x, y, z + mask) for every INCLUDE video -> data/interim/include_raw/
  2. train    - lower body (pose points 23-32) removed everywhere; every training video is also shown as several
                simulated webcam views (random waist-up crops, 4:3 and 16:9, hands leaving the picture), then
                rescaled to the 16:9 geometry exactly like the browser does. Saved as data/models/<run>/
                with "drop_lower_body": true so the recogniser removes the lower body at inference too.
  3. evaluate - on REAL waist-up crops of the test videos, re-extracted with MediaPipe (not simulated).

Usage:  python -m scripts.train_webcam_model extract [--workers 5]
        python -m scripts.train_webcam_model train [--epochs 60]
        python -m scripts.train_webcam_model evaluate [--run transformer_webcam]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ml import config
from ml.preprocessing.webcam_views import TRAIN_ASPECT, full_view, webcam_view

RAW_DIR = config.DATA_DIR / "interim" / "include_raw"
GUIDE = ["HELLO", "HOW_ARE_YOU", "THANK_YOU", "GOOD_MORNING", "GOOD_NIGHT"]


def videos() -> pd.DataFrame:
    df = pd.read_csv(config.METADATA_DIR / "videos.csv")
    return df[df["dataset"] == "INCLUDE"].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- 1. extract
_ext = None


def _extract_one(row: tuple[str, str]) -> str:
    global _ext
    vid, path = row
    out = RAW_DIR / f"{vid}.npz"
    if out.exists():
        return "skip"
    if _ext is None:
        from ml.preprocessing.landmarks import LandmarkExtractor
        _ext = LandmarkExtractor()
    try:
        kp, mask = _ext.extract_video(path)          # same sampling as the original pipeline (<= 64 frames)
    except Exception as exc:  # noqa: BLE001 - unreadable video: report and continue
        return f"fail {vid}: {exc}"
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, kp=kp.astype(np.float32), mask=mask)
    tmp.rename(out)
    return "ok"


def extract(workers: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = videos()
    rows = [(r.video_id, r.local_path) for r in df.itertuples() if not (RAW_DIR / f"{r.video_id}.npz").exists()]
    print(f"[extract] {len(df)} videos, {len(rows)} to do, {workers} workers", flush=True)
    t0, done = time.time(), 0
    # ProcessPoolExecutor raises BrokenProcessPool if a worker dies (multiprocessing.Pool would hang forever);
    # the run is resumable, so just start it again - finished videos are skipped.
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(_extract_one, rows, chunksize=2):
            done += 1
            if res.startswith("fail"):
                print(res, flush=True)
            if done % 50 == 0 or done == len(rows):
                rate = done / (time.time() - t0)
                print(f"[extract] {done}/{len(rows)}  {rate:.2f} videos/s  ~{(len(rows) - done) / max(rate, 1e-9) / 60:.1f} min left", flush=True)


# ---------------------------------------------------------------------------------------------- 3. train
def _load_raw(vid: str):
    d = np.load(RAW_DIR / f"{vid}.npz")
    return d["kp"], d["mask"]


def build_set(df: pd.DataFrame, labels, n_views: int, rng) -> tuple[np.ndarray, np.ndarray]:
    from ml.preprocessing.normalization import to_features
    X, y = [], []
    for r in df.itertuples():
        kp, m = _load_raw(r.video_id)
        if not m.any():
            continue
        views = [full_view(kp, m)] + [webcam_view(kp, m, rng) for _ in range(n_views)]
        for k, mm in views:
            X.append(to_features(k, mm))
            y.append(labels.index[r.gloss])
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def train(epochs: int, run: str, views: int) -> None:
    import torch

    from ml.data.dataset import LabelMap
    from ml.models.factory import build_model
    from ml.training.calibration import TemperatureScaler
    from ml.training.metrics import classification_metrics
    from ml.training.train import _torch_logits, _train_torch

    df = videos()
    df = df[[(RAW_DIR / f"{v}.npz").exists() for v in df["video_id"]]]
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    labels = LabelMap(tr["gloss"].tolist())
    va, te = va[va["gloss"].isin(labels.index)], te[te["gloss"].isin(labels.index)]
    rng = np.random.default_rng(config.SEED)
    Xtr, ytr = build_set(tr, labels, views, rng)
    Xva, yva = build_set(va, labels, 2, rng)
    Xte, yte = build_set(te, labels, 2, rng)
    print(f"[train] {len(labels)} glosses | train {len(Xtr)} views ({len(tr)} videos) | val {len(Xva)} | test {len(Xte)}", flush=True)

    base = json.loads((config.MODELS_DIR / "transformer_official" / "config.json").read_text())
    kwargs = base.get("model_kwargs", {})
    torch.manual_seed(config.SEED)
    model = build_model("transformer", len(labels), **kwargs)
    t0 = time.time()
    model = _train_torch(model, Xtr, ytr, Xva, yva, epochs, 32, 3e-4, config.SEED, lambda *a, **k: print(*a, **k, flush=True))
    logits = lambda X: _torch_logits(model, X, 64)  # noqa: E731
    scaler = TemperatureScaler().fit(logits(Xva), yva)
    test_probs = scaler.transform(logits(Xte))
    metrics = {
        "model": "transformer", "split_mode": "official",
        "warning": "OFFICIAL DATASET SPLIT - no signer IDs, so not signer-independent",
        "test": classification_metrics(test_probs, yte, len(labels)),
        "val": classification_metrics(scaler.transform(logits(Xva)), yva, len(labels)),
        "temperature": scaler.temperature, "n_classes": len(labels),
        "resources": {"train_seconds": round(time.time() - t0, 1)},
        "note": "trained on full-body + simulated waist-up webcam views, lower body removed",
    }
    out = config.MODELS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    labels.save(out / "labels.json")
    scaler.save(out / "temperature.json")
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps({
        "model": "transformer", "model_kwargs": kwargs, "n_classes": len(labels),
        "num_frames": config.NUM_FRAMES, "feature_dim": config.FEATURE_DIM, "datasets": ["INCLUDE"],
        "split_mode": "official", "drop_lower_body": True, "videos_csv": "data/metadata/videos.csv",
        "created": pd.Timestamp.utcnow().isoformat(),
    }, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[train] saved {out}: test (full + simulated webcam views) top1={metrics['test']['top1_accuracy']:.3f}", flush=True)


# ---------------------------------------------------------------------------------------------- 4. evaluate
def evaluate(runs: list[str], n_other: int) -> None:
    """REAL waist-up crops (re-extracted by MediaPipe) of test videos: guide signs + other signs."""
    import cv2

    from ml.inference.predict import Recognizer
    from ml.preprocessing.landmarks import LandmarkExtractor, read_frames

    ex = LandmarkExtractor()
    df = videos()
    te = df[df["split"] == "test"]
    pos = te[te["gloss"].isin(GUIDE)]
    neg = te[~te["gloss"].isin(GUIDE)].sample(n_other, random_state=11)
    recs = {r: Recognizer(config.MODELS_DIR / r) for r in runs}
    rng = np.random.default_rng(5)
    score = {r: {"full_ok": 0, "crop_ok": 0, "other_wrong": 0} for r in runs}
    for kind, rows in (("guide", pos), ("other", neg)):
        for row in rows.itertuples():
            frames = read_frames(row.local_path)
            idx = np.linspace(0, len(frames) - 1, min(64, len(frames))).astype(int)
            frames = [frames[i] for i in idx]
            H, W = frames[0].shape[:2]
            bottom = int(H * rng.uniform(0.5, 0.65))                  # waist-up
            ar = rng.choice([4 / 3, 16 / 9])
            cw = min(W, int(bottom * ar))
            x0 = (W - cw) // 2
            crop = [cv2.resize(f[0:bottom, x0:x0 + cw], (1280, int(1280 / ar))) for f in frames]
            kc, mc = ex.extract_frames(crop)
            kc[..., 1] *= (kc.shape[0] and ((1280 / ar) / 1280) / TRAIN_ASPECT)   # browser 16:9 correction
            kf, mf = ex.extract_frames(frames) if kind == "guide" else (None, None)
            for r, rec in recs.items():
                pc = rec.predict_landmarks(kc, mc)
                if kind == "guide":
                    score[r]["crop_ok"] += pc["gloss"] == row.gloss and not pc["abstained"]
                    pf = rec.predict_landmarks(kf, mf)
                    score[r]["full_ok"] += pf["gloss"] == row.gloss and not pf["abstained"]
                else:
                    score[r]["other_wrong"] += not pc["abstained"]
    for r, s in score.items():
        print(f"[evaluate] {r:22s} guide signs full view {s['full_ok']}/{len(pos)} | waist-up webcam view "
              f"{s['crop_ok']}/{len(pos)} | other signs wrongly labelled {s['other_wrong']}/{len(neg)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "train", "evaluate"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--run", default="transformer_webcam")
    ap.add_argument("--other", type=int, default=30)
    a = ap.parse_args()
    if a.step == "extract":
        extract(a.workers)
    elif a.step == "train":
        train(a.epochs, a.run, a.views)
    else:
        evaluate(["transformer_official", a.run], a.other)
    sys.exit(0)
