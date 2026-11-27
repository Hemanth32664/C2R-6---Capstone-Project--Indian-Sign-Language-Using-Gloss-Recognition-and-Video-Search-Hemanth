"""High-accuracy personal model: fine-tune the webcam model on INCLUDE + the user's own recordings.

Training only on a user's few recordings (the old "personal" mode) learns from scratch on ~10 examples per sign
and forgets every INCLUDE sign. Instead this starts from transformer_webcam (trained on 1,764 INCLUDE videos and
simulated webcam views) and continues training on
  * INCLUDE: full view + simulated waist-up webcam views (keeps the 94 INCLUDE signs and the "not a guide sign"
    background), cached in data/interim/include_views.npz;
  * the user's recordings: each training recording expanded into many variants (off-centre in the window, hands
    lost for a stretch, faster/slower) on top of the usual per-epoch jitter, rotation and scaling.
Accuracy is reported on recordings held out from training (same signer), never on training data.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ml import config
from ml.data.dataset import LabelMap
from ml.preprocessing.normalization import to_features
from ml.preprocessing.webcam_views import full_view, recording_variant, webcam_view

BASE_RUN = "transformer_webcam"
RUN = "personal_finetuned"
RAW_INCLUDE = config.DATA_DIR / "interim" / "include_raw"
CACHE = config.DATA_DIR / "interim" / "include_views.npz"
PERSONAL_RAW = config.DATA_DIR / "personal" / "raw"
VARIANTS = 24          # varied copies of each training recording
TEST_SHARE = 0.25      # recordings held out per sign to measure accuracy
CONFLICT_SHARE = 0.2   # INCLUDE sign that is the base model's top guess for >= 20% of a recorded sign's copies


def available() -> bool:
    return (config.MODELS_DIR / BASE_RUN / "model.pt").exists() and RAW_INCLUDE.exists() and any(RAW_INCLUDE.glob("*.npz"))


def _include_views(log) -> dict:
    """INCLUDE features per split (cached): train = full + 4 webcam views, val/test = full + 2 webcam views."""
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}
    log("Preparing INCLUDE training views (first time only, about a minute)…")
    df = pd.read_csv(config.METADATA_DIR / "videos.csv")
    df = df[df["dataset"] == "INCLUDE"]
    rng = np.random.default_rng(config.SEED)
    out = {}
    for split, n in (("train", 4), ("val", 2), ("test", 2)):
        X, g = [], []
        for r in df[df["split"] == split].itertuples():
            p = RAW_INCLUDE / f"{r.video_id}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            kp, m = d["kp"], d["mask"]
            if not m.any():
                continue
            for k, mm in [full_view(kp, m)] + [webcam_view(kp, m, rng) for _ in range(n)]:
                X.append(to_features(k, mm))
                g.append(r.gloss)
        out[f"X_{split}"] = np.stack(X).astype(np.float32)
        out[f"g_{split}"] = np.array(g)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


def _personal_sets(personal: pd.DataFrame, rng) -> tuple[list, list, list, list]:
    """Hold out TEST_SHARE of each sign's recordings; expand the rest into varied copies."""
    Xtr, gtr, Xte, gte = [], [], [], []
    for gloss, rows in personal.groupby("gloss"):
        ids = rng.permutation(rows["video_id"].tolist())
        n_te = max(1, int(round(TEST_SHARE * len(ids)))) if len(ids) >= 4 else 0
        for i, vid in enumerate(ids):
            p = PERSONAL_RAW / f"{vid}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            kp, m = d["kp"], d["mask"]
            if i < n_te:
                Xte.append(to_features(*full_view(kp, m)))
                gte.append(gloss)
            else:
                Xtr.append(to_features(*full_view(kp, m)))
                gtr.append(gloss)
                for _ in range(VARIANTS):
                    Xtr.append(to_features(*recording_variant(kp, m, rng)))
                    gtr.append(gloss)
    return Xtr, gtr, Xte, gte


def train(personal: pd.DataFrame, epochs: int = 14, log=print, progress=lambda **k: None) -> dict:
    """personal: rows of personal_videos.csv (video_id, gloss) for the signs to learn."""
    import torch

    from ml.models.factory import build_model
    from ml.training.calibration import TemperatureScaler
    from ml.training.metrics import classification_metrics
    from ml.training.train import _torch_logits, _train_torch

    t0 = time.time()
    progress(stage="Preparing data", pct=2)
    inc = _include_views(log)
    rng = np.random.default_rng(config.SEED)
    Ptr, ptr_g, Pte, pte_g = _personal_sets(personal, rng)
    if len(set(ptr_g)) < 1:
        raise ValueError("No recordings found to train on.")

    base_dir = config.MODELS_DIR / BASE_RUN
    base_cfg = json.loads((base_dir / "config.json").read_text())
    base_labels = LabelMap.load(base_dir / "labels.json")
    kwargs = base_cfg.get("model_kwargs", {})
    state = torch.load(base_dir / "model.pt", map_location="cpu")

    # INCLUDE signs that look like one of the user's signs would block it: in live use the user's GOOD was mostly
    # labelled ALRIGHT (a near-identical thumbs-up), and ALRIGHT is not an app sign, so every window was rejected.
    # Find such clashes with the base model and leave those INCLUDE signs out of training.
    base = build_model("transformer", len(base_labels), **kwargs)
    base.load_state_dict(state)
    top = _torch_logits(base, np.stack(Ptr), 64).argmax(1)
    keep_signs = (config.active_signs() or set(base_labels.glosses)) | set(ptr_g)
    conflicts = {}
    for g in sorted(set(ptr_g)):
        idx = [i for i, x in enumerate(ptr_g) if x == g]
        hits = pd.Series([base_labels.glosses[t] for t in top[idx]]).value_counts(normalize=True)
        for c, share in hits.items():
            if c not in keep_signs and share >= CONFLICT_SHARE:
                conflicts[c] = f"{g} ({share:.0%})"
    if conflicts:
        log("[finetune] left out INCLUDE signs that look like yours: "
            + ", ".join(f"{c} ~ {why}" for c, why in conflicts.items()))
        for split in ("train", "val", "test"):
            ok = ~np.isin(inc[f"g_{split}"], list(conflicts))
            inc[f"X_{split}"], inc[f"g_{split}"] = inc[f"X_{split}"][ok], inc[f"g_{split}"][ok]
    kept_base = [g for g in base_labels.glosses if g not in conflicts]
    new = sorted(set(ptr_g) - set(base_labels.glosses))
    labels = LabelMap(kept_base + new)      # LabelMap sorts; map old rows by name below

    Xtr = np.concatenate([inc["X_train"], np.stack(Ptr)])
    ytr = labels.encode(list(inc["g_train"]) + ptr_g)
    Xva, yva = inc["X_val"], labels.encode(list(inc["g_val"]))
    log(f"[finetune] {len(labels)} signs ({len(new)} new: {', '.join(new) or '-'}) | train {len(Xtr)} "
        f"({len(Ptr)} from {len(set(ptr_g))} of your signs) | your held-out recordings {len(Pte)}")

    # start from the webcam model: copy every layer, keep each known sign's classifier row, add rows for new signs
    model = build_model("transformer", len(labels), **kwargs)
    own = model.state_dict()
    for k, v in state.items():
        if k.startswith("head.1."):
            continue
        own[k] = v
    w_old, b_old = state["head.1.weight"], state["head.1.bias"]
    for g in kept_base:
        own["head.1.weight"][labels.index[g]] = w_old[base_labels.index[g]]
        own["head.1.bias"][labels.index[g]] = b_old[base_labels.index[g]]
    model.load_state_dict(own)

    # oversample the user's signs so a handful of recordings is not drowned by thousands of INCLUDE views
    pers_mask = np.zeros(len(Xtr), dtype=bool)
    pers_mask[len(inc["X_train"]):] = True
    reps = max(1, int(round(0.25 * len(inc["X_train"]) / max(1, pers_mask.sum()))))
    Xtr = np.concatenate([Xtr] + [Xtr[pers_mask]] * (reps - 1))
    ytr = np.concatenate([ytr] + [ytr[pers_mask]] * (reps - 1))

    epoch_log = []

    def _log(msg):
        log(msg)
        if msg.startswith("epoch"):
            epoch_log.append(msg)
            progress(stage=f"Training (epoch {len(epoch_log)} of up to {epochs})", pct=5 + int(85 * len(epoch_log) / epochs))

    progress(stage="Training", pct=5)
    model = _train_torch(model, Xtr, ytr, Xva, yva, epochs, 32, 1.5e-4, config.SEED, _log)
    progress(stage="Measuring accuracy", pct=92)
    logits = lambda X: _torch_logits(model, X, 64)  # noqa: E731
    scaler = TemperatureScaler().fit(logits(Xva), yva)

    personal_metrics = None
    if Pte:
        yte = labels.encode(pte_g)
        probs = scaler.transform(logits(np.stack(Pte)))
        personal_metrics = classification_metrics(probs, yte, len(labels))
        personal_metrics["n"] = len(Pte)
        personal_metrics["per_sign"] = {g: float(np.mean([probs[i].argmax() == labels.index[g]
                                                          for i in range(len(pte_g)) if pte_g[i] == g]))
                                        for g in sorted(set(pte_g))}
    inc_test = classification_metrics(scaler.transform(logits(inc["X_test"])), labels.encode(list(inc["g_test"])), len(labels))

    out = config.MODELS_DIR / RUN
    out.mkdir(parents=True, exist_ok=True)
    labels.save(out / "labels.json")
    scaler.save(out / "temperature.json")
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps({
        "model": "transformer", "model_kwargs": kwargs, "n_classes": len(labels), "num_frames": config.NUM_FRAMES,
        "feature_dim": config.FEATURE_DIM, "datasets": ["INCLUDE", "PERSONAL"], "split_mode": "personal",
        "drop_lower_body": True, "base_model": BASE_RUN, "created": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    metrics = {
        "model": "transformer", "split_mode": "personal", "base_model": BASE_RUN,
        "warning": "Your recordings: held-out examples of the same signer (not signer-independent)",
        "test": personal_metrics or inc_test, "personal_test": personal_metrics, "include_test": inc_test,
        "val": classification_metrics(scaler.transform(logits(Xva)), yva, len(labels)),
        "temperature": scaler.temperature, "n_classes": len(labels), "new_signs": new,
        "personal_signs": sorted(set(ptr_g)), "left_out_conflicts": conflicts, "resources": {"train_seconds": round(time.time() - t0, 1)},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    progress(stage="Done", pct=100)
    return metrics
