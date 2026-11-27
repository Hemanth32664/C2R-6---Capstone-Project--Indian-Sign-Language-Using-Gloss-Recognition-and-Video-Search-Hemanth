"""Train, calibrate and evaluate a gloss-recognition model, then save a self-contained bundle.

Bundle layout (data/models/<run_name>/):
    config.json        model name, hyper-parameters, feature layout
    labels.json        gloss list (index = class id)
    model.pt|model.joblib
    temperature.json   calibration temperature fitted on the validation split
    metrics.json       test metrics (+ validation metrics, per-signer accuracy, resource profile)
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml import config
from ml.data.dataset import LabelMap, check_no_leakage, load_features, load_videos, restrict_to_train_glosses
from ml.models.factory import build_model
from ml.preprocessing.normalization import augment
from ml.training.calibration import TemperatureScaler
from ml.training.metrics import classification_metrics, per_group_accuracy


def _load_rgb(df: pd.DataFrame) -> np.ndarray:
    feats = []
    for p in df["rgb_path"]:
        path = Path(p) if Path(p).is_absolute() else config.ROOT / p
        feats.append(np.load(path).astype(np.float32))
    return np.stack(feats)


def load_split_arrays(df: pd.DataFrame, model_name: str) -> np.ndarray:
    X = load_features(df)
    if model_name in ("rgb", "fusion"):
        if "rgb_path" not in df.columns or df["rgb_path"].isna().any():
            raise ValueError("RGB features missing: run scripts/extract_rgb_features.py first")
        X = np.concatenate([X, _load_rgb(df)], axis=2)
    return X


def personal_split(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Split for a personal model recorded by one or two people: per gloss, 60/20/20 by sample.
    The same signer appears in every split, so this measures same-signer accuracy only."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = "train"
    for _, idx in df.groupby("gloss").groups.items():
        idx = rng.permutation(np.asarray(idx))
        if len(idx) >= 5:
            n_te = max(1, round(0.2 * len(idx)))
            df.loc[idx[:n_te], "split"] = "test"
            df.loc[idx[n_te:2 * n_te], "split"] = "val"
    if df["gloss"].nunique() < 2:
        raise ValueError("Record at least 2 different signs before training.")
    return df


# --------------------------------------------------------------------------- torch helpers
def _train_torch(model, Xtr, ytr, Xva, yva, epochs, batch_size, lr, seed, log):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    rng = np.random.default_rng(seed)
    pose_dim = config.FEATURE_DIM
    best_acc, best_state, patience, bad = -1.0, None, 15, 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(Xtr))
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = Xtr[idx].copy()
            # augment the pose part only; RGB features (if any) are left unchanged
            xb[..., :pose_dim] = np.stack([augment(x[..., :pose_dim], rng) for x in xb])
            xb = torch.from_numpy(xb).to(device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_logits = _torch_logits(model, Xva, batch_size)
        val_acc = float((val_logits.argmax(1) == yva).mean()) if len(yva) else 0.0
        log(f"epoch {epoch:3d}  loss {total / len(Xtr):.4f}  val_top1 {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, bad = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"early stopping at epoch {epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _torch_logits(model, X, batch_size=64) -> np.ndarray:
    import torch

    device = next(model.parameters()).device
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            outs.append(model(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 1))


# --------------------------------------------------------------------------- main entry
def train(model_name: str = "transformer", videos_csv: str | Path | None = None, run_name: str | None = None,
          epochs: int = 60, batch_size: int = 32, lr: float = 3e-4, seed: int = config.SEED,
          split_mode: str = "signer", model_kwargs: dict | None = None, verbose: bool = True) -> dict:
    """split_mode='signer' uses the signer-disjoint 'split' column (required).
    split_mode='official' uses a dataset's own published split (e.g. INCLUDE) as-is; leakage is still checked per
    video, but without signer IDs it is not signer-independent and is labelled that way.
    split_mode='random' re-splits randomly WITHOUT leakage protection; it exists only to measure how
    much a leaky split inflates accuracy (negative test NT-1). Never report it as the main result."""
    log = print if verbose else (lambda *a, **k: None)
    model_kwargs = model_kwargs or {}
    df = load_videos(videos_csv)
    if split_mode in ("signer", "official"):
        check_no_leakage(df)
    elif split_mode == "random":
        rng = np.random.default_rng(seed)
        df = df.copy()
        df["split"] = rng.choice(["train", "val", "test"], size=len(df), p=[0.7, 0.15, 0.15])
    elif split_mode == "personal":
        df = personal_split(df, seed)
    else:
        raise ValueError("split_mode must be 'signer', 'official', 'random' or 'personal'")
    df = restrict_to_train_glosses(df)
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    labels = LabelMap(tr["gloss"].tolist())
    Xtr, Xva, Xte = (load_split_arrays(d, model_name) for d in (tr, va, te))
    ytr, yva, yte = (labels.encode(d["gloss"]) for d in (tr, va, te))
    log(f"[train] {model_name}: {len(labels)} glosses | train {len(tr)} val {len(va)} test {len(te)} | split={split_mode}")

    t0 = time.time()
    model = build_model(model_name, len(labels), **model_kwargs)
    if model_name == "logreg":
        model.fit(Xtr, ytr)
        model.n_classes = len(labels)
        logits_fn = model.logits
    else:
        model = _train_torch(model, Xtr, ytr, Xva, yva, epochs, batch_size, lr, seed, log)
        logits_fn = lambda X: _torch_logits(model, X, batch_size)  # noqa: E731
    train_seconds = time.time() - t0

    val_logits, test_logits = logits_fn(Xva), logits_fn(Xte)
    scaler = TemperatureScaler().fit(val_logits, yva)
    test_probs_raw = TemperatureScaler(1.0).transform(test_logits)
    test_probs = scaler.transform(test_logits)

    # resource profile: latency for one clip on the current device
    one = Xte[:1] if len(Xte) else Xtr[:1]
    t1 = time.time()
    for _ in range(20):
        logits_fn(one)
    latency_ms = (time.time() - t1) / 20 * 1000

    metrics = {
        "model": model_name,
        "split_mode": split_mode,
        "warning": {"signer": None,
                    "official": "OFFICIAL DATASET SPLIT - no signer IDs, so not signer-independent",
                    "random": "LEAKY RANDOM SPLIT - comparison only, not a valid result",
                    "personal": "PERSONAL MODEL - same-signer evaluation, not signer-independent"}[split_mode],
        "test": classification_metrics(test_probs, yte, len(labels)),
        "test_ece_before_calibration": classification_metrics(test_probs_raw, yte, len(labels))["ece"],
        "val": classification_metrics(scaler.transform(val_logits), yva, len(labels)),
        "temperature": scaler.temperature,
        "per_signer_test_accuracy": per_group_accuracy(test_probs, yte, te["signer_id"].fillna("unknown")),
        "resources": {"train_seconds": round(train_seconds, 2), "latency_ms_per_clip": round(latency_ms, 2)},
        "n_classes": len(labels),
        "seed": seed,
    }

    run_name = run_name or f"{model_name}_{split_mode}"
    out = config.MODELS_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)
    labels.save(out / "labels.json")
    scaler.save(out / "temperature.json")
    if model_name == "logreg":
        model.save(out / "model.joblib")
        metrics["resources"]["model_mb"] = round((out / "model.joblib").stat().st_size / 1e6, 3)
    else:
        import torch
        torch.save(model.state_dict(), out / "model.pt")
        metrics["resources"]["model_mb"] = round((out / "model.pt").stat().st_size / 1e6, 3)
        metrics["resources"]["parameters"] = int(sum(p.numel() for p in model.parameters()))
    (out / "config.json").write_text(json.dumps({
        "model": model_name, "model_kwargs": model_kwargs, "n_classes": len(labels),
        "num_frames": config.NUM_FRAMES, "feature_dim": config.FEATURE_DIM,
        "created": datetime.now(timezone.utc).isoformat(), "videos_csv": str(videos_csv or "data/metadata/videos.csv"),
        "datasets": sorted(df["dataset"].dropna().astype(str).unique().tolist()) if "dataset" in df else [],
        "split_mode": split_mode,
    }, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.save(out / "test_probs.npy", test_probs)
    np.save(out / "test_labels.npy", yte)
    log(f"[train] saved {out}  test top1={metrics['test']['top1_accuracy']:.4f} top5={metrics['test']['top5_accuracy']:.4f} "
        f"macroF1={metrics['test']['macro_f1']:.4f} ECE={metrics['test']['ece']:.4f}")
    return metrics
