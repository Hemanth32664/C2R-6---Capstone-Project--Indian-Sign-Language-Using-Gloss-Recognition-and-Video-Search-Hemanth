"""Central configuration. Every path and constant used across the project lives here.

Values can be overridden with environment variables (see .env.example).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("LANG70_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("LANG70_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"          # landmark .npy files
METADATA_DIR = DATA_DIR / "metadata"            # videos.csv, glosses.csv, ...
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = Path(os.environ.get("LANG70_MODELS_DIR", DATA_DIR / "models"))
INDEX_DIR = Path(os.environ.get("LANG70_INDEX_DIR", DATA_DIR / "index"))
UPLOAD_DIR = Path(os.environ.get("LANG70_UPLOAD_DIR", DATA_DIR / "uploads"))

# ---- Landmark layout (MediaPipe) -------------------------------------------
N_POSE = 33          # BlazePose body landmarks
N_HAND = 21          # per hand
N_KEYPOINTS = N_POSE + 2 * N_HAND   # 75 = pose + left hand + right hand
N_COORDS = 3         # x, y, z
FEATURE_DIM = N_KEYPOINTS * N_COORDS  # 225 values per frame

POSE_SLICE = slice(0, N_POSE)
LEFT_HAND_SLICE = slice(N_POSE, N_POSE + N_HAND)
RIGHT_HAND_SLICE = slice(N_POSE + N_HAND, N_KEYPOINTS)

# BlazePose indices used for normalisation
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

# ---- Sequence settings ------------------------------------------------------
NUM_FRAMES = int(os.environ.get("LANG70_NUM_FRAMES", 32))   # frames sampled per clip

# ---- Video validation limits --------------------------------------------
MAX_VIDEO_SECONDS = float(os.environ.get("LANG70_MAX_VIDEO_SECONDS", 20))
MAX_UPLOAD_MB = float(os.environ.get("LANG70_MAX_UPLOAD_MB", 50))
MIN_FRAMES = 8
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}

# ---- Inference --------------------------------------------------------------
CONFIDENCE_THRESHOLD = float(os.environ.get("LANG70_CONFIDENCE_THRESHOLD", 0.5))
TOP_K = 5
LIVE_WINDOW_VOTES = 5   # predictions kept per live session for temporal smoothing

# ---- Active vocabulary: the signs of the Sign guide ---------------------------------
# Recognition, the gloss list, search and recording are limited to these glosses (data on disk is kept).
# A restricted model answers only when the active signs together get at least MIN_ACTIVE_MASS of its probability;
# on INCLUDE test videos this kept 9/11 guide signs and wrongly labelled 1/60 other signs (without it: 57/60).
ACTIVE_SIGNS_FILE = Path(os.environ.get("LANG70_ACTIVE_SIGNS_FILE", Path(__file__).resolve().parents[1] / "data" / "metadata" / "active_signs.txt"))
MIN_ACTIVE_MASS = float(os.environ.get("LANG70_MIN_ACTIVE_MASS", 0.3))


def active_signs() -> set[str] | None:
    """The active glosses, or None when everything is allowed (LANG70_ALL_SIGNS=1 or no list file)."""
    if os.environ.get("LANG70_ALL_SIGNS") == "1" or not ACTIVE_SIGNS_FILE.exists():
        return None
    signs = {line.strip().upper() for line in ACTIVE_SIGNS_FILE.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")}
    from ml import custom_signs  # words added by users are always active
    signs |= custom_signs.glosses()
    return signs or None

SEED = int(os.environ.get("LANG70_SEED", 42))


def rel(path) -> str:
    """Store paths relative to the project root when possible, absolute otherwise (e.g. data on Google Drive)."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, METADATA_DIR, SPLITS_DIR, MODELS_DIR, INDEX_DIR, UPLOAD_DIR):
        d.mkdir(parents=True, exist_ok=True)
