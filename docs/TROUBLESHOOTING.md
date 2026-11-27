# Troubleshooting

| Error / symptom | Cause | Fix |
| --- | --- | --- |
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | mediapipe ≥ 0.10.3x removed the legacy API (the AI4Bharat INCLUDE scripts use it) | Either `pip install mediapipe==0.10.14` (legacy Holistic, used automatically) or keep the new version and run `python scripts/download_mediapipe_models.py` (Tasks API, used automatically) |
| `LandmarkExtractorUnavailable: MediaPipe Tasks models missing` | Tasks API needs `.task` files | `python scripts/download_mediapipe_models.py` |
| mediapipe import fails with a NumPy error | old mediapipe built against NumPy 1.x | `pip install "numpy<2"` together with mediapipe 0.10.14, or use the latest mediapipe |
| `LeakageError: ... appear in more than one split` | the same signer/file is in train and test | rebuild splits: `scripts/prepare_dataset.py` (signer-disjoint) — never disable the check |
| `ValueError: ... has shape (...); re-run scripts/extract_landmarks.py` | features made with a different `LANG70_NUM_FRAMES` | delete `data/processed/` and `landmark_path` values, re-extract |
| Training accuracy high, test accuracy very low | signer shift or too little data | more signers, augmentation, pose normalisation; report the signer-holdout gap honestly |
| `CUDA out of memory` | batch too large | `--batch-size 8`, smaller `d_model`, or train on CPU; the service falls back to another bundle (degraded mode) |
| API returns 503 "No recognition model is loaded" | no bundle in `data/models` | `python scripts/train.py --model logreg` (or `--all`) |
| API returns 503 "Landmark extraction unavailable" | MediaPipe not installed / models missing | see the first two rows; `/api/recognize/landmarks` still works |
| API returns 403 "Consent is required" | upload without consent (intended, NT-3) | call `POST /api/consent` first (the UI does this) |
| Live camera: 422 "Video could not be opened" | OpenCV build without WebM support | install `ffmpeg` and `opencv-python` (not headless) or convert clips to MP4 in the browser |
| Search returns nothing for a word | word not in `glosses.csv` and not a gloss in the library | add the gloss/translations/related words to `data/metadata/glosses.csv`, or set `LANG70_TEXT_MODEL` for neural semantic search |
| Video does not play in search results | entry has no local video file (synthetic / landmark-only) or licence restricts playback | expected; real datasets with `local_path` play |
| `Exception ignored ... PoseLandmarker.__del__ ... NoneType object is not callable` at the end of a script | MediaPipe Tasks graphs garbage-collected after Python began shutting down (harmless) | call `extractor.close()` before the script ends (the API does this on shutdown)
| `sqlite3.OperationalError: no such table` | DB created before a model change | delete `data/lang70.db` (dev only) and restart |
| Frontend shows "Backend not reachable" | API not running on :8000 | start `uvicorn backend.main:app --port 8000`; Vite proxies `/api` |
| CORS error when frontend is on another host | origin not allowed | set `LANG70_CORS_ORIGINS` |

## "No person detected: shoulders were visible in only N% of frames"

The recogniser refuses to answer when the upper body is not in view, because the landmarks are
measured relative to the shoulders. Sit about 1–1.5 m from the camera so your head, shoulders and
both hands are in the picture, face the camera, and add light from the front. Uploaded landmark
files must contain MediaPipe image coordinates (0–1), not already-normalised values.
