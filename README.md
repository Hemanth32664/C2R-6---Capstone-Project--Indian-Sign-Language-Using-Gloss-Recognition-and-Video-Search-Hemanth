# LANG-70 — Indian Sign Language Recognition, Translation and Query-Based Video Search

One platform with three ML stages and a web app:

| Stage | Input → Output | Implementation |
| --- | --- | --- |
| 1. ISL recognition | sign video → gloss (+ top-5, calibrated confidence, abstention) | MediaPipe landmarks → Pose Transformer / BiLSTM / RGB+pose fusion (PyTorch); scikit-learn baseline |
| 2. ISL translation | gloss sequence → sentence (EN) / words (HI, TE, TA, KN) | rule-based baseline + optional fine-tuned T5 (`scripts/train_gloss2text.py`) |
| 3. ISL video retrieval | text / multilingual query or a video → ranked signs with clip timestamps | keyword + semantic + metadata hybrid ranking; video embeddings in FAISS |

Web app (React) pages: Home · Recognize · Translate · Search (text + video) · Live camera · Review (reviewer corrections) · Admin dashboard.
Backend: FastAPI + SQLAlchemy (SQLite by default, PostgreSQL in Docker).

---

## 0. Run it on your computer with your webcam (real-world mode)

**macOS:** double-click `start_mac.command` (first time: right-click → Open → Open).
**Windows:** double-click `start_windows.bat`. **Linux:** `bash start_linux.sh`.

The first run installs everything (needs Python 3.10–3.12 and internet, about 5–10 minutes), then opens
http://localhost:8000. When the browser asks, click **Allow** for the camera. On macOS also allow the browser under
System Settings → Privacy & Security → Camera if prompted.

1. **Teach signs** page: enter your name, choose a sign (e.g. HELLO), press *Record 2-second sample* 8–15 times per sign,
   for at least 2 signs. Only body/hand landmark points are stored, never video.
2. Press **Train** (admin token `lang@admin`; choose the fast baseline or the Pose Transformer). The new model becomes active immediately.
3. **Live camera** page: press *Start camera* and sign. Hand tracking runs in the browser; the recognised sign, the running
   sentence and its English translation appear on the right.

A model trained on your own recordings is a *personal* model: it is evaluated on held-out samples of the same signer.
For signer-independent results use INCLUDE / ISL-DATA (section 2) and have several people record on the Teach page.

### macOS one-click real-data pipeline

| Double-click | What it does | Progress / status files (in `data/raw/`) |
| --- | --- | --- |
| `get_data.command` | INCLUDE split + 6 categories (Greetings, Colours, Animals, People, Places, Days and Time; 18 parts, 21.9 GB) into `~/LANG70_data` (outside iCloud). Resumes after interruptions and waits out internet outages of up to ~4 h. | `download.log`, `DOWNLOAD_STATUS` |
| `process_data.command` | waits for the download → vocabulary → video list (official split) → landmarks → baseline, BiLSTM, Transformer → search index → evaluation | `process.log`, `PROCESS_STATUS` |
| `translate_model.command` | iSign sentences → pseudo-gloss pairs → fine-tune T5-small → compare with the rules on the 42 reference sentences | `translate.log`, `TRANSLATE_STATUS` |
| `resume_all.command` | (re)starts all three in their own Terminal windows; finished jobs are skipped | — |

The practice (synthetic) models are kept in `data/models_synthetic/` as a backup. Then run `start_mac.command`.

## 1. Quick start (about 5 minutes, no dataset download)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py --synthetic --epochs 30        # data -> train -> index -> evaluate -> tests
uvicorn backend.main:app --port 8000                      # API + docs at http://localhost:8000/docs

cd frontend && npm install && npm run dev                 # UI at http://localhost:5173
```

`--synthetic` creates a **synthetic** landmark dataset (24 glosses, 10 signers) so every stage can be run and
tested without videos. **Synthetic numbers prove only that the code works — never report them as results.**
Upload-a-video recognition needs MediaPipe (see section 3); search, translation and the landmark endpoint work
immediately.

## 2. Real data (INCLUDE first, then expand)

INCLUDE (263 words, CC-BY-4.0) is still on Zenodo (record 4010759, 56.8 GB in per-category zips). Its old
GitHub / Google Drive split links are gone; the official train/val/test split now lives on Hugging Face
(`ai4bharat/INCLUDE`). `scripts/download_include.py` fetches both, so you can start with a few categories.

```bash
python scripts/download_include.py --splits-only            # official split -> data/raw/include_splits.csv
python scripts/download_include.py --list                   # parts and sizes
python scripts/download_include.py --categories Greetings Colours Animals   # start small (~8 GB)
#   or --include-50 (the INCLUDE-50 subset's categories), or --all (56.8 GB)

python scripts/prepare_dataset.py --format include --root data/raw/INCLUDE \
       --splits data/raw/include_splits.csv            # add --include-50 for the 50-word subset
python scripts/download_mediapipe_models.py
python scripts/extract_landmarks.py
python scripts/train.py --all --epochs 80                # logreg + BiLSTM + Transformer
python scripts/build_index.py
python scripts/evaluate.py                               # tables + figures in results/
```
INCLUDE has no signer IDs, so its official split is not signer-independent: say so in the report. For
signer-independent numbers, add ISL-DATA (`--format isl_data`) or several people recording on the Teach page.
Optional RGB and fusion models (GPU recommended): `python scripts/extract_rgb_features.py && python scripts/train.py --model fusion`

A GPU (Google Colab) is recommended for the deep models: see `notebooks/LANG70_colab.ipynb`.
Always open `data/metadata/videos.csv` and spot-check glosses and signers after step 2.

## 3. What was verified, and how

| Part | How it was verified |
| --- | --- |
| Video validation, MediaPipe Tasks landmark extraction on real videos of people | run on real video files; pose and both hands detected |
| Real-video pipeline: prepare_dataset → extract_landmarks → train → build_index → evaluate → recognize | run end to end on a small real-video set |
| FastAPI server (all routes), SQLAlchemy/SQLite, consent, review, admin, telemetry | real `uvicorn` server; 9 API tests with TestClient + curl of every route; zero 5xx responses |
| React UI incl. live camera (fake camera device) | full browser run against the real server: recognize, translate, search (text + video), live, review, admin, withdraw consent |
| Preprocessing, splits + leakage check, metrics, calibration, translation grammar, chrF, search, retrieval metrics | 19 unit tests |
| Gloss-to-English translation | 30 hand-written reference sentences (`data/metadata/translation_refs.csv`): chrF 88.75, 25/30 exact |
| Quality gates: no person (shoulders seen in < 30% of frames) or no hands (< 30%) → "not sure", never a confident answer | API test with an empty frame and an all-zero recording |
| Whole pipeline from an empty data folder | `python scripts/run_all.py --synthetic` in a clean copy: same numbers, 28 passed / 1 skipped |
| PyTorch models (LSTM, Transformer) | trained and evaluated on a MacBook (Apple Silicon, Python 3.12, `start_mac.command`): Transformer 98.4% top-1, BiLSTM 72.9% on unseen signers of the synthetic set (20 epochs). The fusion model needs RGB features from real videos. |
| macOS packaging | FAISS + PyTorch in one process crashes on macOS (OpenMP clash, SIGSEGV); the exact NumPy index is used there by default (`LANG70_FAISS=1` to force FAISS). The environment lives in `~/.lang70/venv`, outside iCloud-synced folders. |

If any step fails on your machine, see `docs/TROUBLESHOOTING.md`.

## 4. Project structure

```
ml/            preprocessing (video, landmarks, normalisation), data (splits, leakage), models, training, inference
search/        text embeddings, FAISS/NumPy index, hybrid ranking, retrieval metrics
translation/   gloss dictionary + rule-based translator, optional seq2seq
backend/       FastAPI app: api/ (routes), services/ (model service, telemetry), database/ (SQLAlchemy), schemas/
frontend/      React + Vite UI
scripts/       prepare_dataset, extract_landmarks, train, build_index, evaluate, run_all, ...
data/metadata/ glosses.csv (5-language dictionary), search_queries.csv (retrieval test set), videos.csv (generated)
tests/         unit, model and API tests
docs/          architecture, troubleshooting, evaluation protocol
```

## 5. API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/health | models loaded, degraded mode, extractor and index status |
| GET/POST/DELETE | /api/consent/text, /api/consent, /api/consent/{id} | consent text, record consent, withdraw + delete data |
| POST | /api/recognize | video upload → gloss, confidence, top-5, translations (consent required) |
| POST | /api/recognize/live | webcam window → per-session smoothed gloss |
| POST | /api/recognize/landmarks | client-side landmarks (75×3 per frame) → gloss; no video leaves the device |
| POST | /api/translate | gloss sequence → sentence / words |
| GET | /api/glosses, /api/glosses/{gloss} | dictionary entries |
| POST | /api/search | text query → ranked signs with clips (hybrid / keyword / semantic) |
| POST | /api/search/video | video query → similar library clips |
| GET | /api/videos/{id}, /api/videos/{id}/clip | metadata, video stream (licence-checked) |
| GET/POST | /api/review/queue, /api/review/{prediction_id}, /api/review/export | reviewer correction workflow (token) |
| GET | /api/admin/stats | library, model, usage and latency statistics (token) |

Reviewer/admin endpoints need header `X-Admin-Token` (env `LANG70_ADMIN_TOKEN`, default `lang@admin` — change it for shared deployments).

## 6. Evaluation produced by `scripts/evaluate.py`

* Recognition: top-1/top-5 accuracy with 95% CI, macro precision/recall/F1, ECE before/after calibration, latency, model size, per-signer accuracy, confusion matrix, reliability diagram.
* Leakage experiment: the same model on a random split vs the signer-disjoint split (NT-1).
* Translation: chrF and exact match of the rule-based translator against `data/metadata/translation_refs.csv` (outputs in `results/translation_outputs.csv`).
* Search: keyword vs semantic vs hybrid — Precision@5, Recall@5/10, mAP@10, MRR, nDCG@5 (weights tuned on validation queries, reported on test queries). Extend `data/metadata/search_queries.csv` with manually verified queries for your real library.
* Video-to-video retrieval: each test clip queries the library; relevant = other clips of the same gloss.

Report only numbers you produced on real data, e.g. "Our Pose Transformer achieved X% top-1 on the
official INCLUDE test split", and cite published numbers separately as other studies' results.

## 7. Limitations to state in the report

* Results describe only the signers, regions and signs in the datasets used; ISL varies regionally.
* Isolated-sign recognition is not sentence understanding; gloss sequences are not English sentences (NT-2).
* Translation: iSign (CC BY-NC-SA 4.0) gives English sentences but no glosses, so `scripts/build_isign_pairs.py` derives
  *pseudo-glosses* (no articles/auxiliaries, base forms, time first, SOV, WH/negation last). T5-small fine-tuned on 20,000
  pairs reached chrF 57.8 / BLEU 27.8 on held-out iSign sentences, but chrF 64.1 vs 90.5 for the rules on the 42 curated
  references, so the app keeps the rule-based translator (`prefer_over_rules: false` in `data/models/gloss2text/metrics.json`).
  Report T5 as the learned baseline and note that pseudo-glosses are not real ISL annotations.
* INCLUDE's published split has no signer IDs, so INCLUDE results are on the *official* split, not a verified
  signer-independent one. Signer-independent claims need extra signers (e.g. friends recording on the Teach page).
* Dictionary translations in `glosses.csv` should be checked by native speakers.
* Respect each dataset's licence; do not redistribute videos whose licence forbids it.
