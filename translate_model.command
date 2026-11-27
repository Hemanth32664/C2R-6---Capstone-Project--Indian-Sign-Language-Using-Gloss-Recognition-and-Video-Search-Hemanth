#!/bin/bash
# LANG-70: train the neural gloss -> English translator (T5-small) on iSign sentences.
#   iSign CSV (data/external/isign) -> pseudo-gloss pairs -> fine-tune t5-small -> compare with the rule-based
#   translator on the hand-written references. The app switches to T5 only if it scores higher.
# Progress: data/raw/translate.log and data/raw/TRANSLATE_STATUS.
cd "$(dirname "$0")" || exit 1
mkdir -p data/raw
LOG="$PWD/data/raw/translate.log"; STATUS="$PWD/data/raw/TRANSLATE_STATUS"
exec > >(tee -a "$LOG") 2>&1
fail() { echo "FAILED: $1"; echo "FAILED $1 $(date)" > "$STATUS"; read -r -p "Press Enter to close"; exit 1; }
step() { echo ""; echo "== $(date '+%H:%M:%S') $1 =="; echo "RUNNING $1" > "$STATUS"; }
export PYTHONUNBUFFERED=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0   # plain HTTPS download (the Xet transfer failed on this network)
source "$HOME/.lang70/venv/bin/activate" || fail "no environment - run start_mac.command once first"
caffeinate -dimsu -w $$ &

step "installing translation packages (first run only)"
python -m pip install -q "transformers>=4.44" "datasets>=2.18" "sacrebleu>=2.4" sentencepiece "accelerate>=0.30" \
  || fail "pip install"

step "building gloss -> English pairs from iSign"
python scripts/build_isign_pairs.py --max-train 20000 || fail "build_isign_pairs"

step "fine-tuning t5-small (about 30-60 minutes)"
python scripts/train_gloss2text.py --csv data/metadata/isign_pairs.csv --base-model google-t5/t5-small --epochs 3 --batch-size 16 \
       --out data/models/gloss2text || fail "train_gloss2text"
rm -rf data/models/gloss2text_runs

echo "DONE $(date)" > "$STATUS"
echo "== Translation model done. Results: data/models/gloss2text/metrics.json =="
