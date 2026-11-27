"""Library videos, consent management, reviewer workflow, admin statistics and health."""
from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.api.deps import DB, SERVICE, require_admin
from backend.database.models import Consent, Prediction, Review, SearchHistory, UserUpload
from backend.schemas.schemas import ConsentIn, ConsentOut, ReviewIn
from backend.services.model_service import ModelService
from backend.services.telemetry import telemetry
from ml import config

router = APIRouter(prefix="/api", tags=["videos, consent, review, admin"])

CONSENT_TEXT_V1 = (
    "Your video is used only to recognise the sign you perform. By default it is deleted immediately after "
    "processing. You may choose to let us keep the video and/or the body/hand landmarks (no face image) for "
    "review and research. You can withdraw consent at any time, which deletes everything stored."
)


# ------------------------------------------------------------------------------ videos
def _library_row(svc: ModelService, video_id: str):
    if svc.search is None:
        raise HTTPException(503, "Library not loaded")
    rows = svc.search.segments[svc.search.segments["video_id"].astype(str) == video_id]
    if rows.empty:
        raise HTTPException(404, f"Unknown video {video_id}")
    return rows.iloc[0]


@router.get("/videos/{video_id}")
def video_detail(video_id: str, svc: ModelService = SERVICE):
    r = _library_row(svc, video_id)
    segs = svc.search.segments[svc.search.segments["video_id"].astype(str) == video_id]
    clean = lambda v: None if v != v else v  # noqa: E731  (NaN -> None)
    return {"video_id": video_id, "dataset": clean(r.get("dataset")), "signer_id": clean(r.get("signer_id")),
            "license": clean(r.get("license")), "duration": clean(r.get("duration")),
            "has_file": isinstance(r.get("local_path"), str) and Path(r["local_path"]).exists(),
            "segments": [{"gloss": s["gloss"], "start": clean(s.get("start_time")), "end": clean(s.get("end_time"))}
                         for s in segs.to_dict("records")]}


@router.get("/videos/{video_id}/clip")
def video_clip(video_id: str, svc: ModelService = SERVICE):
    """Stream a library video. The browser seeks to the segment with #t=start,end in the URL."""
    r = _library_row(svc, video_id)
    path = r.get("local_path")
    if not isinstance(path, str) or not Path(path).exists():
        raise HTTPException(404, "No playable file for this video (landmark-only or synthetic entry).")
    licence = str(r.get("license") or "").lower()
    if "no-redistribution" in licence or "restricted" in licence:
        raise HTTPException(403, "This dataset's licence does not allow playback in the app.")
    return FileResponse(path, media_type="video/mp4")


PREVIEW_DIR = config.DATA_DIR / "previews"
_preview_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)


@router.get("/videos/{video_id}/preview")
def video_preview(video_id: str, svc: ModelService = SERVICE):
    """Small web preview of a library clip: centred 4:3, 480 px, 15 fps, no sound (~0.3 MB instead of ~20 MB).

    Made with ffmpeg on first request and cached in data/previews/; without ffmpeg the original file is sent."""
    r = _library_row(svc, video_id)
    path = r.get("local_path")
    if not isinstance(path, str) or not Path(path).exists():
        raise HTTPException(404, "No playable file for this video (landmark-only or synthetic entry).")
    licence = str(r.get("license") or "").lower()
    if "no-redistribution" in licence or "restricted" in licence:
        raise HTTPException(403, "This dataset's licence does not allow playback in the app.")
    if not re.fullmatch(r"[\w.-]+", video_id):
        raise HTTPException(400, "Bad video id")
    out = PREVIEW_DIR / f"{video_id}.mp4"
    ffmpeg = shutil.which("ffmpeg") or next((p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
                                            if Path(p).exists()), None)
    if not out.exists() and ffmpeg:
        with _preview_locks[video_id]:
            if not out.exists():
                PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.mp4")
                cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", path, "-an",
                       "-vf", "crop='min(iw,ih*4/3)':ih,scale=480:-2,fps=15", "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
                try:
                    subprocess.run(cmd, check=True, timeout=90, capture_output=True)
                    tmp.replace(out)
                except (subprocess.SubprocessError, OSError):
                    tmp.unlink(missing_ok=True)
    if out.exists():
        return FileResponse(out, media_type="video/mp4", headers={"Cache-Control": "public, max-age=86400"})
    return FileResponse(path, media_type="video/mp4")


# ------------------------------------------------------------------------------ consent
@router.get("/consent/text")
def consent_text():
    return {"version": "v1", "text": CONSENT_TEXT_V1}


@router.post("/consent", response_model=ConsentOut)
def create_consent(body: ConsentIn, db: Session = DB):
    if not body.agreed:
        raise HTTPException(400, "Consent must be explicitly agreed to.")
    c = Consent(purpose=body.purpose, store_video=body.store_video, store_landmarks=body.store_landmarks,
                allow_research_use=body.allow_research_use)
    db.add(c)
    db.commit()
    return ConsentOut(consent_id=c.id, purpose=c.purpose, store_video=c.store_video,
                      store_landmarks=c.store_landmarks, allow_research_use=c.allow_research_use)


@router.delete("/consent/{consent_id}")
def withdraw_consent(consent_id: str, db: Session = DB):
    """Withdraw consent: deletes stored videos/landmarks and predictions linked to it."""
    c = db.get(Consent, consent_id)
    if c is None:
        raise HTTPException(404, "Consent not found")
    deleted_files = 0
    for up in db.scalars(select(UserUpload).where(UserUpload.consent_id == consent_id)):
        for p in (up.video_path, up.landmark_path):
            if p and Path(p).exists():
                Path(p).unlink()
                deleted_files += 1
        up.video_path = up.landmark_path = None
    preds = list(db.scalars(select(Prediction).where(Prediction.consent_id == consent_id)))
    for p in preds:
        for r in db.scalars(select(Review).where(Review.prediction_id == p.id)):
            db.delete(r)
        db.delete(p)
    c.withdrawn_at = datetime.now(timezone.utc)
    db.commit()
    return {"withdrawn": True, "deleted_files": deleted_files, "deleted_predictions": len(preds)}


# ------------------------------------------------------------------------------ review
@router.get("/review/queue", dependencies=[Depends(require_admin)])
def review_queue(limit: int = 50, db: Session = DB):
    query = select(Prediction).where(Prediction.review_status == "pending")
    active = config.active_signs()
    if active is not None:  # only predictions of Sign-guide signs (older out-of-guide ones stay in the database)
        query = query.where(Prediction.gloss.in_(sorted(active)))
    preds = db.scalars(query.order_by(Prediction.created_at.desc()).limit(limit))
    out = []
    for p in preds:
        up = db.get(UserUpload, p.upload_id) if p.upload_id else None
        out.append({"prediction_id": p.id, "gloss": p.gloss, "confidence": p.confidence, "top_k": p.top_k,
                    "abstained": p.abstained, "model": p.model, "created_at": p.created_at.isoformat(),
                    "has_video": bool(up and up.video_path)})
    return out


@router.post("/review/{prediction_id}", dependencies=[Depends(require_admin)])
def submit_review(prediction_id: str, body: ReviewIn, db: Session = DB):
    p = db.get(Prediction, prediction_id)
    if p is None:
        raise HTTPException(404, "Prediction not found")
    if body.action == "correct" and not body.corrected_gloss:
        raise HTTPException(422, "corrected_gloss is required for action 'correct'")
    version = (db.scalar(select(func.count()).select_from(Review).where(Review.prediction_id == prediction_id)) or 0) + 1
    db.add(Review(prediction_id=prediction_id, reviewer=body.reviewer, action=body.action,
                  corrected_gloss=(body.corrected_gloss or "").upper() or None, comment=body.comment, version=version))
    p.review_status = {"accept": "accepted", "correct": "corrected", "reject": "rejected"}[body.action]
    db.commit()
    return {"prediction_id": prediction_id, "status": p.review_status, "version": version}


@router.get("/review/export", dependencies=[Depends(require_admin)])
def export_reviews(db: Session = DB):
    """All reviewer corrections as CSV (versioned), for re-training."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["prediction_id", "predicted_gloss", "confidence", "action", "corrected_gloss", "reviewer", "version", "created_at"])
    for r, p in db.execute(select(Review, Prediction).join(Prediction, Review.prediction_id == Prediction.id)):
        w.writerow([p.id, p.gloss, p.confidence, r.action, r.corrected_gloss, r.reviewer, r.version, r.created_at.isoformat()])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=reviews.csv"})


# ------------------------------------------------------------------------------ admin & health
@router.get("/admin/stats", dependencies=[Depends(require_admin)])
def admin_stats(db: Session = DB, svc: ModelService = SERVICE):
    seg = svc.search.segments if svc.search else None
    top_searches = db.execute(select(SearchHistory.query, func.count().label("n")).group_by(SearchHistory.query)
                              .order_by(func.count().desc()).limit(10)).all()
    n_pred = db.scalar(select(func.count()).select_from(Prediction)) or 0
    n_abst = db.scalar(select(func.count()).select_from(Prediction).where(Prediction.abstained.is_(True))) or 0
    avg_lat = db.scalar(select(func.avg(Prediction.latency_ms))) or 0
    metrics = {}
    if svc.recognizer:
        mp = svc.recognizer.bundle_dir / "metrics.json"
        if mp.exists():
            import json
            metrics = json.loads(mp.read_text()).get("test", {})
    return {
        "library": {
            "videos": int(seg["video_id"].nunique()) if seg is not None else 0,
            "segments": int(len(seg)) if seg is not None else 0,
            "glosses": int(seg["gloss"].nunique()) if seg is not None else 0,
            "signers": int(seg["signer_id"].nunique()) if seg is not None else 0,
            "datasets": sorted(seg["dataset"].dropna().astype(str).unique().tolist()) if seg is not None else [],
        },
        "model": {"version": svc.recognizer.version if svc.recognizer else None, "degraded": svc.degraded,
                  "test_metrics": metrics,
                  "available": [p.parent.name for p in config.MODELS_DIR.glob("*/config.json") if p.parent.name != "gloss2text"]},
        "usage": {"predictions": n_pred, "abstained": n_abst, "avg_inference_ms": round(float(avg_lat), 1),
                  "searches": db.scalar(select(func.count()).select_from(SearchHistory)) or 0,
                  "top_searches": [{"query": q, "count": n} for q, n in top_searches],
                  "pending_reviews": db.scalar(select(func.count()).select_from(Prediction)
                                               .where(Prediction.review_status == "pending")) or 0},
        "telemetry": telemetry.snapshot(),
    }


@router.get("/health")
def health(svc: ModelService = SERVICE):
    status = svc.status()
    status["status"] = "ok" if status["recognizer"] and not status["degraded_mode"] else "degraded"
    return status
