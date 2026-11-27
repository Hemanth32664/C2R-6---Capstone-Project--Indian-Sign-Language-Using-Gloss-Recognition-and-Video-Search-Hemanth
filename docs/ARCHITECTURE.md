# Architecture

```
                 USER (browser: React)
                   │ video / camera / text query
                   ▼
            FastAPI backend ──── consent gate (NT-3) ── SQLAlchemy DB (consents, predictions, reviews, search history)
          ┌────────┴──────────────────────────┐
          ▼                                   ▼
   VIDEO PIPELINE                       QUERY PIPELINE
   validate (OpenCV)                    tokenise (Indic-safe)
   MediaPipe landmarks [T,75,3]         keyword + exact-gloss scores
   normalise / resample [32,225]        text embedding (TF-IDF or sentence-transformer)
   ┌──────────┴──────────┐              metadata (category) score
   pose-only models   RGB features      hybrid score = a·kw + b·gloss + c·semantic + d·meta
   (LSTM, Transformer)  (ResNet-18)                  │
   └────── fusion ──────┘                            │
          ▼                                          │
   temperature-scaled softmax → abstain if < threshold
          ▼                                          ▼
   GLOSS ──► translation (rules / seq2seq)      ranked signs + clips (start–end)
     └────► embedding ──► FAISS video index ◄── video query
```

## Mapping to the KL specification

| Spec item | Where |
| --- | --- |
| O2 pose & video baselines, signer-disjoint | `ml/models/*`, `ml/data/dataset.py` (split + leakage check), `scripts/train.py --all` |
| O3 translation + query-based word presence/search | `translation/`, `search/`, `scripts/train_gloss2text.py` |
| O4 calibration | `ml/training/calibration.py`, reliability diagram in `scripts/evaluate.py` |
| O4 reviewer correction | `/api/review/*`, Review page, CSV export for retraining |
| O4 accessible UX | skip link, keyboard navigation, ARIA live regions, high-contrast and large-text modes, captions/labels |
| O4 privacy | consent before upload, delete-by-default, landmark-only storage option, withdrawal deletes data |
| O4 degraded mode / recovery | `ModelService` falls back to the next valid bundle, `degraded_mode` flag in every response; bundles are versioned folders |
| O5 KPIs | `scripts/evaluate.py` (accuracy, top-k, F1, ECE, per-signer, retrieval metrics, latency) |
| NT-1 signer leakage | `check_no_leakage`, random-split comparison run |
| NT-2 gloss ≠ language | translation responses state their method; UI note; gloss-only output never labelled as a sentence |
| NT-3 consent | `require_consent` in every upload route; `tests/test_api.py` |
| NT-4 preprocessing leakage | per-clip normalisation only; augmentation applied only to training batches after the split |
| NT-5 throughput / size | upload size and duration limits, frame down-sampling, 413/422 responses, latency telemetry |
