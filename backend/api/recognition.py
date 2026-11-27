"""Recognition endpoints: uploaded video, live webcam windows, and client-side landmarks."""
from __future__ import annotations

import logging

import time
import uuid

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.api.deps import DB, SERVICE, keep_or_delete, require_consent, require_user, save_upload
from backend.database.models import Prediction, UserUpload
from backend.schemas.schemas import LandmarksIn
from backend.services.model_service import ModelService
from ml import config
from ml.preprocessing.video import VideoValidationError

router = APIRouter(prefix="/api", tags=["recognition"])


_log = logging.getLogger("uvicorn.error")


def _store_prediction(db: Session, result: dict, kind: str, consent_id: str | None, upload_id: str | None,
                      latency_ms: float, reviewable: bool = True) -> str:
    """reviewable=False for live camera windows: nothing is kept to review them by, and at ~1.4 windows/s they
    would flood the reviewer queue, so they are stored as 'live' instead of 'pending'."""
    pred = Prediction(consent_id=consent_id, upload_id=upload_id, kind=kind, gloss=result["gloss"],
                      confidence=result["confidence"], top_k=result["top_k"], abstained=result["abstained"],
                      model=result["model"], degraded=result.get("degraded_mode", False), latency_ms=latency_ms,
                      review_status=("pending" if reviewable else "live") if result["abstained"] else "auto")
    db.add(pred)
    db.commit()
    return pred.id


async def _recognize_upload(video: UploadFile, consent_id: str, db: Session, svc: ModelService, kind: str):
    consent = require_consent(consent_id, db)
    path = await save_upload(video)
    t0 = time.perf_counter()
    try:
        result = await run_in_threadpool(svc.recognize_video, path, consent.store_landmarks)
    except VideoValidationError as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:  # no model / extractor -> service unavailable, clearly reported
        path.unlink(missing_ok=True)
        raise HTTPException(503, str(exc)) from exc
    latency = (time.perf_counter() - t0) * 1000
    landmarks = result.pop("_landmarks", None)
    upload = UserUpload(id=uuid.uuid4().hex, consent_id=consent.id)
    upload.video_path = keep_or_delete(path, consent.store_video, config.DATA_DIR / "consented_uploads")
    if consent.store_landmarks and landmarks is not None:
        lm_dir = config.DATA_DIR / "consented_landmarks"
        lm_dir.mkdir(parents=True, exist_ok=True)
        lm_path = lm_dir / f"{upload.id}.npz"
        np.savez_compressed(lm_path, kp=landmarks[0], mask=landmarks[1])
        upload.landmark_path = str(lm_path)
    db.add(upload)
    db.commit()
    result["prediction_id"] = _store_prediction(db, result, kind, consent.id, upload.id, latency)
    result["latency_ms"] = round(latency, 1)
    result["stored"] = {"video": upload.video_path is not None, "landmarks": upload.landmark_path is not None}
    return result


@router.post("/recognize", dependencies=[Depends(require_user)])
async def recognize(video: UploadFile = File(...), consent_id: str = Form(...), db: Session = DB,
                    svc: ModelService = SERVICE):
    """Upload one sign clip -> gloss, calibrated confidence, top-5, translations; abstains when unsure."""
    return await _recognize_upload(video, consent_id, db, svc, "recognize")


@router.post("/recognize/live", dependencies=[Depends(require_user)])
async def recognize_live(video: UploadFile = File(...), consent_id: str = Form(...), session_id: str = Form(...),
                         db: Session = DB, svc: ModelService = SERVICE):
    """Webcam mode: the browser sends short overlapping clips; results are smoothed per session."""
    result = await _recognize_upload(video, consent_id, db, svc, "live")
    return svc.live_update(session_id, result)


@router.post("/recognize/landmarks", dependencies=[Depends(require_user)])
def recognize_landmarks(body: LandmarksIn, db: Session = DB, svc: ModelService = SERVICE):
    """For clients that run MediaPipe themselves: send frames x 75 x 3 landmarks (no video leaves the device)."""
    consent = require_consent(body.consent_id, db)
    t0 = time.perf_counter()
    try:
        result = svc.recognize_landmarks(np.asarray(body.landmarks, dtype=np.float32))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    latency = (time.perf_counter() - t0) * 1000
    live = bool(body.session_id)
    result["prediction_id"] = _store_prediction(db, result, "landmarks", consent.id, None, latency, reviewable=not live)
    # numbers only (no landmarks or images): lets an admin see from the log why live windows are rejected
    _log.info("live window: %s %.2f abstained=%s guide_match=%s model_top=%s hands=%s body=%s frames=%d%s",
              result["gloss"], result["confidence"], result["abstained"], result.get("active_mass"), result.get("raw_top"),
              result.get("hand_detection_rate"), result.get("body_visibility_rate"), len(body.landmarks),
              f' reason="{result["message"]}"' if result.get("message") else "")
    if body.session_id:
        return svc.live_update(body.session_id, result)
    return result
