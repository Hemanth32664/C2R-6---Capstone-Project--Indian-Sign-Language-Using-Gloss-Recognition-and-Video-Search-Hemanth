"""Download the MediaPipe Tasks model files needed by mediapipe >= 0.10.3x (where mp.solutions was removed).

    python scripts/download_mediapipe_models.py

Alternative: `pip install mediapipe==0.10.14` and the legacy Holistic API is used instead (no download).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.preprocessing.landmarks import HAND_MODEL, MODEL_DIR, POSE_MODEL  # noqa: E402

URLS = {
    POSE_MODEL: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    HAND_MODEL: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for path, url in URLS.items():
        if path.exists() and path.stat().st_size > 0:
            print(f"exists: {path}")
            continue
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
        print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
