#!/bin/bash
# LANG-70: turn the downloaded INCLUDE videos into trained models and evaluation results.
#   waits for get_data.command to finish -> prepare -> landmarks -> train (baseline, BiLSTM, Transformer)
#   -> search index -> evaluation. Safe to re-run: finished steps are skipped or resumed.
# Progress: data/raw/process.log and data/raw/PROCESS_STATUS in this folder.
cd "$(dirname "$0")" || exit 1
mkdir -p data/raw
LOG="$PWD/data/raw/process.log"; STATUS="$PWD/data/raw/PROCESS_STATUS"
exec > >(tee -a "$LOG") 2>&1
fail() { echo "FAILED: $1"; echo "FAILED $1 $(date)" > "$STATUS"; read -r -p "Press Enter to close"; exit 1; }
step() { echo ""; echo "== $(date '+%H:%M:%S') $1 =="; echo "RUNNING $1" > "$STATUS"; }
export PYTHONUNBUFFERED=1 KMP_DUPLICATE_LIB_OK=TRUE
source "$HOME/.lang70/venv/bin/activate" || fail "no environment - run start_mac.command once first"
caffeinate -dimsu -w $$ &
DATA="$HOME/LANG70_data"
# MediaPipe 1.0.1 crashes on macOS when it opens the pose/hand models (google-ai-edge/mediapipe#6356); 1.0.0 works.
python -c "import mediapipe as m, sys; sys.exit(m.__version__ == '1.0.1')" 2>/dev/null || {
  echo "Switching MediaPipe 1.0.1 -> 1.0.0 (1.0.1 has a macOS bug)..."
  python -m pip install -q "mediapipe==1.0.0" || python -m pip install -q "mediapipe>=0.10.21,<1.0.1" || fail "install mediapipe"
}

step "waiting for the download to finish"
until grep -q "^DONE" data/raw/DOWNLOAD_STATUS 2>/dev/null; do
  grep -q "^FAILED" data/raw/DOWNLOAD_STATUS 2>/dev/null && fail "download failed - see data/raw/download.log"
  sleep 60
done

step "keeping the practice (synthetic) setup as a backup"
if [ -f data/metadata/videos.csv ] && grep -q SYNTHETIC data/metadata/videos.csv; then
  mv data/metadata/videos.csv data/metadata/videos_synthetic.csv
  mkdir -p data/models_synthetic
  for m in logreg_signer logreg_random lstm_signer transformer_signer; do
    [ -d "data/models/$m" ] && mv "data/models/$m" data/models_synthetic/
  done
  [ -d data/index/video ] && mv data/index/video data/index/video_synthetic
fi

step "adding the INCLUDE words to the dictionary"
python scripts/add_include_vocabulary.py || fail "vocabulary"

if [ ! -f data/metadata/videos.csv ]; then
  step "building the video list from INCLUDE (official split)"
  python scripts/prepare_dataset.py --format include --root "$DATA/INCLUDE" \
         --splits data/raw/include_splits.csv || fail "prepare_dataset"
fi

step "checking that MediaPipe runs on this Mac"
SMOKE='import numpy as np; from ml.preprocessing.landmarks import LandmarkExtractor as L; e = L(); e.extract_frames([np.zeros((480, 640, 3), np.uint8)] * 3); e.close(); print("MediaPipe OK")'
python -c "$SMOKE" || {
  echo "MediaPipe failed its test - trying version 0.10.21 instead..."
  python -m pip install -q "mediapipe==0.10.21" && python -c "$SMOKE" || fail "MediaPipe does not run on this Mac"
}

step "extracting body and hand landmarks with MediaPipe (longest step)"
python scripts/extract_landmarks.py || fail "extract_landmarks"

step "training: baseline, BiLSTM and Pose Transformer"
if [ -f data/models/transformer_official/metrics.json ] && [ -f data/models/lstm_official/metrics.json ] \
   && [ -f data/models/logreg_official/metrics.json ]; then echo "already trained - skipping"
else python scripts/train.py --all --epochs 80 --split-mode official || fail "train"; fi
[ data/models/logreg_random/metrics.json -nt data/models/logreg_official/metrics.json ] 2>/dev/null \
  || python scripts/train.py --model logreg --split-mode random || fail "train random split"

step "building the search index"
[ -f data/index/video/ids.json ] && [ data/index/video/ids.json -nt data/models/transformer_official/metrics.json ] \
  && echo "index up to date - skipping" || python scripts/build_index.py || fail "build_index"

step "evaluation (tables and figures in results/)"
python scripts/evaluate.py || fail "evaluate"

echo "DONE $(date)" > "$STATUS"
echo ""; echo "== All done. Restart the app (start_mac.command) to use the new models. =="
