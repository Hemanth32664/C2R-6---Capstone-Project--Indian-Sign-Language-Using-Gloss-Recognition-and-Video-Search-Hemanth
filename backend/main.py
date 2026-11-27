"""FastAPI application.

    uvicorn backend.main:app --reload --port 8000
    open http://localhost:8000/docs   (interactive API documentation)
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api import auth, personal, recognition, search_translate, videos_consent
from backend.api.deps import get_service
from backend.database.database import init_db
from backend.services.telemetry import telemetry
from ml import config

log = logging.getLogger("lang70")
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.ensure_dirs()
    init_db()
    auth.ensure_admin()
    svc = get_service()  # load models once at start-up
    log.info("LANG-70 ready: %s", svc.status())
    yield
    svc.close()  # release MediaPipe cleanly on shutdown


app = FastAPI(title="LANG-70 Indian Sign Language Platform", version="1.0.0", lifespan=lifespan,
              description="ISL gloss recognition, gloss-to-text translation and query-based video search.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("LANG70_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"], allow_headers=["*"],
)


@app.middleware("http")
async def record_latency(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 - never leak a stack trace to the client
        log.exception("Unhandled error on %s", request.url.path)
        response = JSONResponse({"detail": "Internal server error"}, status_code=500)
    if not request.url.path.startswith("/api"):  # app files: always revalidate so an updated build shows at once
        response.headers.setdefault("Cache-Control", "no-cache")
    if request.url.path.startswith("/api"):
        route = request.scope.get("route")
        telemetry.record(getattr(route, "path", request.url.path), (time.perf_counter() - t0) * 1000, response.status_code)
    return response


app.include_router(auth.router)
app.include_router(recognition.router)
app.include_router(search_translate.router)
app.include_router(videos_consent.router)
app.include_router(personal.router)

# Serve the built React app (npm run build) from the same server, if present.
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith(("api/", "mediapipe/")):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        return FileResponse(FRONTEND_DIST / "index.html")
