#!/bin/bash
# LANG-70 start for Linux: bash start_linux.sh
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
[ -f .venv/.installed ] || { pip install -r requirements.txt && touch .venv/.installed; } || exit 1
python scripts/download_mediapipe_models.py
if [ ! -f data/metadata/videos.csv ]; then python scripts/run_all.py --synthetic --epochs 20 --skip-tests || exit 1
elif [ ! -f data/index/video/ids.json ]; then python scripts/build_index.py && python scripts/evaluate.py || exit 1; fi
export LANG70_ADMIN_TOKEN="${LANG70_ADMIN_TOKEN:-lang@admin}"
(sleep 4; xdg-open http://localhost:8000 >/dev/null 2>&1) &
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
