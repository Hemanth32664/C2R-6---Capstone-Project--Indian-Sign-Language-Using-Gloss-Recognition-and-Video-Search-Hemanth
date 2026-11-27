"""Translation, gloss dictionary and search endpoints."""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.api.deps import DB, SERVICE, require_consent, require_user, save_upload
from backend.database.models import SearchHistory
from backend.schemas.schemas import SearchIn, TranslateIn
from backend.services.model_service import ModelService
from ml import config
from ml.preprocessing.video import VideoValidationError, validate_video

router = APIRouter(prefix="/api", tags=["translation & search"])


@router.post("/translate")
def translate(body: TranslateIn, svc: ModelService = SERVICE):
    """Gloss sequence -> sentence (English) or word-by-word translation (hi/te/ta/kn).

    Only Sign-guide signs are translated; others are left out and listed in `not_in_guide`."""
    active = config.active_signs()
    glosses = [g.strip().upper() for g in body.glosses if g.strip()]
    outside = [g for g in glosses if active is not None and g not in active]
    kept = [g for g in glosses if g not in outside]
    if not kept:
        raise HTTPException(422, f"None of these are Sign-guide signs: {', '.join(outside) or '-'}")
    try:
        result = svc.translate(kept, body.target_language)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {**result, "not_in_guide": outside}


@router.get("/glosses")
def list_glosses(svc: ModelService = SERVICE):
    """The active vocabulary (the Sign-guide signs; everything with LANG70_ALL_SIGNS=1)."""
    active = config.active_signs()
    library = set(svc.search.segments["gloss"]) if svc.search else set()
    return [{"gloss": g, "english": e.words["en"], "category": e.category, "in_library": g in library}
            for g, e in sorted(svc.dictionary.entries.items()) if active is None or g in active]


@router.get("/glosses/{gloss}")
def gloss_detail(gloss: str, svc: ModelService = SERVICE):
    active = config.active_signs()
    if active is not None and gloss.upper() not in active:
        raise HTTPException(404, f"'{gloss}' is not one of the signs in the Sign guide")
    if svc.search:
        info = svc.search.gloss_info(gloss)
    else:
        e = svc.dictionary.get(gloss)
        info = e.to_dict() if e else None
    if not info or (not info.get("translations") and not info.get("videos")):
        raise HTTPException(404, f"Unknown gloss '{gloss}'")
    return info


@router.post("/search")
def search(body: SearchIn, db: Session = DB, svc: ModelService = SERVICE):
    """Text / multilingual query -> ranked signs with clip timestamps."""
    if svc.search is None:
        raise HTTPException(503, "Search library not loaded (data/metadata/videos.csv missing)")
    t0 = time.perf_counter()
    results = svc.search.search_text(body.query, top_k=body.top_k, mode=body.mode)
    latency = (time.perf_counter() - t0) * 1000
    db.add(SearchHistory(query=body.query, mode=body.mode, n_results=len(results),
                         top_gloss=results[0]["gloss"] if results else None, latency_ms=latency))
    db.commit()
    return {"query": body.query, "mode": body.mode, "encoder": svc.search.encoder.model_name,
            "latency_ms": round(latency, 1), "results": results}


@router.post("/search/video", dependencies=[Depends(require_user)])
async def search_by_video(video: UploadFile = File(...), consent_id: str = Form(...), top_k: int = Form(10),
                          db: Session = DB, svc: ModelService = SERVICE):
    """Video-to-video search: find library clips that look like the uploaded sign."""
    require_consent(consent_id, db)
    if svc.search is None or svc.search.video_index is None:
        raise HTTPException(503, "Video index not built. Run scripts/build_index.py")
    path = await save_upload(video)
    try:
        await run_in_threadpool(validate_video, path)
        emb, hand_rate = await run_in_threadpool(svc.embed_video, path)
    except VideoValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)  # query videos are never stored
    warning = None
    if hand_rate < 0.3:
        warning = (f"Hands were visible in only {hand_rate:.0%} of frames, so these matches are unreliable. "
                   "Re-record with both hands in view.")
    return {"hand_detection_rate": round(hand_rate, 3), "warning": warning,
            "results": svc.search.search_video(emb, top_k=max(1, min(top_k, 50)))}
