#!/bin/bash
# LANG-70 one-click start for macOS. Double-click this file (first time: right-click > Open).
cd "$(dirname "$0")" || exit 1
echo "== LANG-70 Indian Sign Language Platform =="

# ---- find Python 3.10-3.12 (MediaPipe has no wheels for newer versions yet)
PY=""
for c in python3.12 python3.11 python3.10 \
         /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 \
         /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys;print(sys.version_info[0]*100+sys.version_info[1])' 2>/dev/null)
    if [ -n "$v" ] && [ "$v" -ge 310 ] && [ "$v" -le 312 ]; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ] && command -v brew >/dev/null 2>&1; then
  echo "Python 3.10-3.12 not found. Installing Python 3.12 with Homebrew (first run only)..."
  brew install python@3.12 && PY="$(brew --prefix)/bin/python3.12"
fi
if [ -z "$PY" ]; then
  echo "Python 3.10-3.12 is required (MediaPipe does not support newer versions yet)."
  echo "Install Python 3.12 from https://www.python.org/downloads/macos/ and run this again."
  read -r -p "Press Enter to close"; exit 1
fi
echo "Using $($PY --version)"

# ---- virtual environment OUTSIDE this folder: Desktop/Documents are often synced to iCloud,
#      and syncing (or a full iCloud) breaks a 1-2 GB environment with thousands of files.
VENV="$HOME/.lang70/venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating virtual environment in $VENV (first run only)..."
  mkdir -p "$HOME/.lang70" && "$PY" -m venv "$VENV" || { read -r -p "Could not create the environment. Press Enter"; exit 1; }
fi
source "$VENV/bin/activate"
STAMP="$VENV/.installed-$(shasum requirements.txt | cut -c1-12)"
if [ ! -f "$STAMP" ]; then
  echo "Installing packages (first run only, 5-10 minutes)..."
  python -m pip install --upgrade pip >/dev/null
  python -m pip install -r requirements.txt && touch "$STAMP" || { echo "Install failed - see messages above"; read -r -p "Press Enter"; exit 1; }
fi

python scripts/download_mediapipe_models.py || { read -r -p "Could not download the MediaPipe models (internet needed once). Press Enter"; exit 1; }
export KMP_DUPLICATE_LIB_OK=TRUE   # PyTorch and other packages may each bundle OpenMP on macOS
if [ ! -f data/metadata/videos.csv ]; then
  echo "Preparing demo data and models (first run only, a few minutes)..."
  python scripts/run_all.py --synthetic --epochs 20 --skip-tests || { read -r -p "Setup failed - see messages above. Press Enter"; exit 1; }
elif [ ! -f data/index/video/ids.json ]; then
  echo "Finishing setup: building the search index and evaluation..."
  python scripts/build_index.py && python scripts/evaluate.py || { read -r -p "Setup failed - see messages above. Press Enter"; exit 1; }
fi

export LANG70_ADMIN_TOKEN="${LANG70_ADMIN_TOKEN:-lang@admin}"
if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port 8000 is busy (is LANG-70 already running?). Opening it."
  open "http://localhost:8000"; exit 0
fi
echo ""
echo "LANG-70 is starting at http://localhost:8000 (the browser opens by itself)."
echo "Allow the camera when the browser asks. Admin token: $LANG70_ADMIN_TOKEN"
echo "Keep this window open while you use the app. Press Ctrl+C to stop."
(
  for i in $(seq 1 60); do
    curl -fs http://127.0.0.1:8000/api/health >/dev/null 2>&1 && break
    sleep 1
  done
  if [ -d "/Applications/Google Chrome.app" ]; then open -a "Google Chrome" "http://localhost:8000/#/teach"
  else open "http://localhost:8000/#/teach"; fi
) &
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
