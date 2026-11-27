"""Real-world mode: record your own signs with the webcam (landmarks only), train, and use the model.

The browser runs MediaPipe on the camera and sends only landmarks ([frames, 75, 3]); no video is uploaded.
Samples are stored as dataset 'PERSONAL' in the same unified metadata layer as INCLUDE/ISL-DATA.
"""
from __future__ import annotations

import re
import threading
import time
import traceback
import uuid

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.api.deps import DB, SERVICE, require_admin, require_consent, require_user
from backend.database.models import User
from backend.services.model_service import ModelService
from ml import config, custom_signs
from ml.data.dataset import VIDEO_COLUMNS, load_videos, save_videos
from ml.preprocessing.landmarks import HAND_MODEL, POSE_MODEL, hand_detection_rate
from ml.preprocessing.normalization import to_features

router = APIRouter(tags=["personal dataset & training"])
PERSONAL_CSV = config.METADATA_DIR / "personal_videos.csv"
TRAIN_CSV = config.METADATA_DIR / "personal_train.csv"  # the signs with enough samples, used for training
MIN_SAMPLES = 5
_lock = threading.Lock()
_job: dict = {"state": "idle"}


class SampleIn(BaseModel):
    consent_id: str
    signer: str | None = Field(None, max_length=40)   # ignored when logged in: the account name is used
    gloss: str = Field(..., min_length=1, max_length=60)
    landmarks: list[list[list[float]]] = Field(..., min_length=12, max_length=300)


class TrainIn(BaseModel):
    model: str = Field("finetune", pattern="^(finetune|logreg|lstm|transformer)$")
    epochs: int = Field(60, ge=1, le=500)


def _clean(text: str) -> str:
    return re.sub(r"[^\w]+", "_", text.strip()).strip("_").upper()


def _load_personal() -> pd.DataFrame:
    if PERSONAL_CSV.exists():
        return load_videos(PERSONAL_CSV)
    return pd.DataFrame(columns=VIDEO_COLUMNS)


# ----------------------------------------------------------------------------- MediaPipe model files for the browser
@router.get("/mediapipe/{name}", include_in_schema=False)
def mediapipe_model(name: str):
    files = {POSE_MODEL.name: POSE_MODEL, HAND_MODEL.name: HAND_MODEL}
    path = files.get(name)
    if path is None or not path.exists():
        raise HTTPException(404, "Model file missing. Run: python scripts/download_mediapipe_models.py")
    return FileResponse(path, media_type="application/octet-stream")


# ----------------------------------------------------------------------------- recording
@router.post("/api/dataset/sample")
def add_sample(body: SampleIn, db: Session = DB, user: User = Depends(require_user)):
    consent = require_consent(body.consent_id, db)
    if not consent.store_landmarks:
        raise HTTPException(403, "To record training samples, give consent to store landmarks (no video is stored).")
    kp = np.asarray(body.landmarks, dtype=np.float32)
    if kp.ndim != 3 or kp.shape[1:] != (config.N_KEYPOINTS, config.N_COORDS):
        raise HTTPException(422, f"landmarks must have shape [frames, {config.N_KEYPOINTS}, 3]")
    mask = np.abs(kp).sum(axis=2) > 0
    rate = hand_detection_rate(mask)
    if rate < 0.5:
        raise HTTPException(422, f"Hands were visible in only {rate:.0%} of frames. Keep both hands in view and record again.")
    gloss, signer = _clean(body.gloss), _clean(user.username)
    active = config.active_signs()
    if active is not None and gloss not in active:
        raise HTTPException(422, f"'{gloss}' is not in the Sign guide. Pick one of: {', '.join(sorted(active))}.")
    vid = f"PERS_{uuid.uuid4().hex[:10]}"
    raw_dir = config.DATA_DIR / "personal" / "raw"
    feat_dir = config.PROCESSED_DIR / "personal"
    raw_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_dir / f"{vid}.npz", kp=kp, mask=mask)
    np.save(feat_dir / f"{vid}.npy", to_features(kp, mask))
    row = {c: None for c in VIDEO_COLUMNS}
    row.update({"video_id": vid, "dataset": "PERSONAL", "landmark_path": config.rel(feat_dir / f"{vid}.npy"),
                "signer_id": signer, "group_id": signer, "gloss": gloss, "english_text": gloss.replace("_", " ").lower(),
                "start_time": 0.0, "end_time": round(len(kp) / 30.0, 2), "duration": round(len(kp) / 30.0, 2),
                "fps": 30.0, "split": "train", "license": "own recording (consented)", "confidence": 1.0})
    with _lock:
        df = pd.concat([_load_personal(), pd.DataFrame([row])], ignore_index=True)
        save_videos(df, PERSONAL_CSV)
    return {"video_id": vid, "gloss": gloss, "signer": signer, "frames": int(len(kp)), "hand_rate": round(rate, 3),
            "count_for_gloss": int((df["gloss"] == gloss).sum())}


@router.get("/api/dataset/summary")
def dataset_summary():
    df = _load_personal()
    counts = df.groupby("gloss").size().sort_values(ascending=False) if len(df) else pd.Series(dtype=int)
    return {"samples": int(len(df)), "glosses": {g: int(n) for g, n in counts.items()},
            "signers": sorted(df["signer_id"].dropna().unique().tolist()) if len(df) else [],
            "trainable_glosses": [g for g, n in counts.items() if n >= MIN_SAMPLES],
            "ready_to_train": bool((counts >= MIN_SAMPLES).sum() >= 2) if len(counts) else False,
            # fine-tuning also learns from INCLUDE, so one recorded sign is enough
            "ready_to_finetune": bool((counts >= MIN_SAMPLES).sum() >= 1) if len(counts) else False,
            "finetune_available": _finetune_available()}


def _finetune_available() -> bool:
    try:
        from ml.training import finetune
        return finetune.available()
    except Exception:  # noqa: BLE001
        return False


@router.delete("/api/dataset/gloss/{gloss}", dependencies=[Depends(require_admin)])
def delete_gloss(gloss: str):
    with _lock:
        df = _load_personal()
        keep = df[df["gloss"] != _clean(gloss)]
        save_videos(keep, PERSONAL_CSV)
    return {"deleted": int(len(df) - len(keep))}


# ----------------------------------------------------------------------------- training
def _run_finetune(svc: ModelService) -> None:
    """Best accuracy: fine-tune the webcam model on INCLUDE + the recordings (ml/training/finetune.py)."""
    from ml.training import finetune

    df = _load_personal()
    active = config.active_signs()
    if active is not None:
        df = df[df["gloss"].isin(active)]
    counts = df.groupby("gloss").size()
    df = df[df["gloss"].isin(counts[counts >= MIN_SAMPLES].index)]
    metrics = finetune.train(df, log=lambda m: _job["log"].append(m),
                             progress=lambda **k: _job.update(progress=k))
    version = svc.reload(config.MODELS_DIR / finetune.RUN)
    pt = metrics.get("personal_test") or {}
    _job.update(state="done", finished=time.time(), metrics=metrics["test"], model_version=version,
                glosses=metrics["n_classes"], personal_signs=metrics["personal_signs"], new_signs=metrics["new_signs"],
                per_sign=pt.get("per_sign"), include_top1=metrics["include_test"]["top1_accuracy"],
                left_out=metrics.get("left_out_conflicts") or {},
                warning=metrics["warning"])


def _run_training(model: str, epochs: int, svc: ModelService) -> None:
    from ml.training.train import train

    _job.update(state="running", started=time.time(), model=model, log=[], progress={"stage": "Starting", "pct": 0})
    if model == "finetune":
        try:
            _run_finetune(svc)
        except Exception as exc:  # noqa: BLE001 - report the failure to the UI
            _job.update(state="failed", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-2000:])
        return
    try:
        run = f"personal_{model}"
        df = _load_personal()
        active = config.active_signs()
        if active is not None:
            df = df[df["gloss"].isin(active)]
        counts = df.groupby("gloss").size()
        save_videos(df[df["gloss"].isin(counts[counts >= MIN_SAMPLES].index)], TRAIN_CSV)  # skip signs with too few samples
        metrics = train(model, TRAIN_CSV, run_name=run, epochs=epochs, batch_size=16, split_mode="personal",
                        verbose=False)
        version = svc.reload(config.MODELS_DIR / run)
        _job.update(state="done", finished=time.time(), metrics=metrics["test"], model_version=version,
                    glosses=metrics["n_classes"], warning=metrics["warning"])
    except Exception as exc:  # noqa: BLE001 - report the failure to the UI
        _job.update(state="failed", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-2000:])


@router.post("/api/train", dependencies=[Depends(require_admin)])
def start_training(body: TrainIn, svc: ModelService = SERVICE):
    if _job.get("state") == "running":
        raise HTTPException(409, "Training is already running.")
    summary = dataset_summary()
    if body.model == "finetune":
        if not summary["finetune_available"]:
            raise HTTPException(422, "Fine-tuning needs the webcam model and INCLUDE landmarks "
                                     "(python -m scripts.train_webcam_model extract). Choose another model.")
        if not summary["ready_to_finetune"]:
            raise HTTPException(422, f"Record at least one sign {MIN_SAMPLES} or more times before training.")
    elif not summary["ready_to_train"]:
        raise HTTPException(422, "Record at least 2 different signs with 5 or more samples each before training (signs with fewer samples are left out).")
    if body.model != "logreg":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise HTTPException(422, "PyTorch is not installed; choose 'logreg' or run: pip install torch") from exc
    threading.Thread(target=_run_training, args=(body.model, body.epochs, svc), daemon=True).start()
    return {"started": True, "model": body.model}


@router.get("/api/train/status")
def training_status():
    return {k: v for k, v in _job.items() if k != "trace"}


# ----------------------------------------------------------------------------- custom words
class CustomSignIn(BaseModel):
    english: str = Field(..., min_length=1, max_length=60)
    pos: str = Field("noun", pattern="^(noun|verb|adj|greeting)$")
    translations: dict[str, str] = Field(default_factory=dict)
    description: str = Field("", max_length=300)
    show_demo: bool = False


def _custom_out(row: dict, counts: dict) -> dict:
    return {"gloss": row["gloss"], "english": row["english"], "pos": row["pos"], "description": row["description"],
            "translations": {"en": row["english"], "hi": row["hindi"], "te": row["telugu"], "ta": row["tamil"],
                             "kn": row["kannada"]},
            "created_by": row["created_by"], "created_at": row["created_at"], "show_demo": row["show_demo"] == "1",
            "samples": int(counts.get(row["gloss"], 0))}


@router.get("/api/custom-signs")
def list_custom_signs():
    df = _load_personal()
    counts = df.groupby("gloss").size().to_dict() if len(df) else {}
    return [_custom_out(r, counts) for r in custom_signs.load()]


@router.post("/api/custom-signs")
def add_custom_sign(body: CustomSignIn, user: User = Depends(require_user), svc: ModelService = SERVICE):
    gloss = custom_signs.to_gloss(body.english)
    active = config.active_signs()
    if (gloss in active) if active is not None else (gloss in svc.dictionary):
        raise HTTPException(409, f"'{gloss}' is already a sign in the app.")
    allowed = {k: v for k, v in body.translations.items() if k in ("hi", "te", "ta", "kn")}
    try:
        row = custom_signs.add(body.english, user.username, allowed, body.pos, body.description, body.show_demo)
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    svc.refresh_vocabulary()
    return _custom_out(row, {})


@router.delete("/api/custom-signs/{gloss}")
def delete_custom_sign(gloss: str, user: User = Depends(require_user), svc: ModelService = SERVICE):
    row = custom_signs.get(gloss)
    if row is None:
        raise HTTPException(404, "Custom word not found.")
    if user.role != "admin" and row["created_by"] != user.username:
        raise HTTPException(403, "Only the person who added this word, or an admin, can delete it.")
    custom_signs.remove(gloss)
    svc.refresh_vocabulary()
    return {"deleted": row["gloss"], "note": "Its recordings are kept but no longer used for training."}


@router.get("/api/custom-signs/{gloss}/demo")
def custom_sign_demo(gloss: str):
    """Skeleton replay (body + hand points only, no image) of a recording, if the creator allowed it."""
    row = custom_signs.get(gloss)
    if row is None or row["show_demo"] != "1":
        raise HTTPException(404, "No demonstration available for this word.")
    df = _load_personal()
    df = df[(df["gloss"] == row["gloss"]) & (df["signer_id"] == _clean(row["created_by"]))] if len(df) else df
    if not len(df):
        raise HTTPException(404, "This word has not been recorded yet.")
    raw = config.DATA_DIR / "personal" / "raw" / f"{df.iloc[0]['video_id']}.npz"
    if not raw.exists():
        raise HTTPException(404, "Recording not found.")
    kp = np.load(raw)["kp"]
    kp[:, :11] = 0.0  # face points are never shared
    return {"gloss": row["gloss"], "fps": 30, "frames": np.round(kp, 4).tolist()}
