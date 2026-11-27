#!/bin/bash
# LANG-70: download the INCLUDE split + a first set of categories into ~/LANG70_data (outside iCloud).
# Progress and status are written to data/raw/download.log and data/raw/DOWNLOAD_STATUS in this folder.
cd "$(dirname "$0")" || exit 1
mkdir -p data/raw
LOG="$PWD/data/raw/download.log"; STATUS="$PWD/data/raw/DOWNLOAD_STATUS"
exec > >(tee -a "$LOG") 2>&1
export PYTHONUNBUFFERED=1
fail() { echo "FAILED: $1"; echo "FAILED $1" > "$STATUS"; read -r -p "Press Enter to close"; exit 1; }
echo "== $(date) LANG-70 data download =="
source "$HOME/.lang70/venv/bin/activate" || fail "no environment - run start_mac.command once first"
echo "RUNNING" > "$STATUS"
caffeinate -dimsu -w $$ &          # keep the Mac awake while this window runs
DATA="$HOME/LANG70_data"; mkdir -p "$DATA"
python -m pip install -q "pyarrow>=14" || fail "pip install pyarrow"
python scripts/download_include.py --splits-only || fail "split download"
ok=0
for try in 1 2 3; do   # the downloader already rides out ~4 h outages; this restarts it if it still stops
  python scripts/download_include.py --categories Greetings Colours Animals People Places "Days and Time" \
         --out "$DATA/INCLUDE" && { ok=1; break; }
  echo "Download stopped (try $try of 3) - waiting 5 minutes, then resuming where it left off..."; sleep 300
done
[ "$ok" = 1 ] || fail "video download"
echo "DONE $(date)" > "$STATUS"
echo "== Download finished. You can close this window. =="
