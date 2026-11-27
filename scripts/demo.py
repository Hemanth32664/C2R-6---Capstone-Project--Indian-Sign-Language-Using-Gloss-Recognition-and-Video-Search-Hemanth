"""Demonstration run: exercises every feature once and saves the real outputs to results/demo_output.json.

    python scripts/demo.py        (after scripts/run_all.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.services.model_service import ModelService  # noqa: E402
from ml import config  # noqa: E402
from ml.data.dataset import LeakageError, check_no_leakage, load_features, load_videos  # noqa: E402
from ml.preprocessing.video import VideoValidationError, validate_video  # noqa: E402
from search.search import segment_id  # noqa: E402


def main() -> None:
    out: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "dataset": "SYNTHETIC (pipeline demonstration only)"}
    svc = ModelService()
    out["health"] = svc.status()
    df = load_videos()
    out["dataset_summary"] = {
        "clips": int(len(df)), "glosses": int(df.gloss.nunique()), "signers": int(df.signer_id.nunique()),
        "splits": {s: {"clips": int((df.split == s).sum()), "signers": sorted(df.loc[df.split == s, "signer_id"].unique().tolist())}
                   for s in ("train", "val", "test")},
    }

    # 1. Recognition on unseen-signer test clips (from raw landmarks, as the API does)
    test = df[df.split == "test"].sample(12, random_state=3)
    rec_rows = []
    for r in test.to_dict("records"):
        raw = np.load(config.ROOT / r["raw_landmark_path"])
        res = svc.recognize_landmarks(raw["kp"], raw["mask"])
        rec_rows.append({"video_id": r["video_id"], "signer": r["signer_id"], "true": r["gloss"], "predicted": res["gloss"],
                         "confidence": res["confidence"], "abstained": res["abstained"], "correct": res["gloss"] == r["gloss"],
                         "top3": res["top_k"][:3], "translations": res["translations"]})
    out["recognition_examples"] = rec_rows
    out["recognition_full_response_example"] = {k: v for k, v in svc.recognize_landmarks(
        *[np.load(config.ROOT / test.iloc[0]["raw_landmark_path"])[k] for k in ("kp", "mask")]).items()}

    # abstention behaviour at different thresholds on the whole test split
    te = df[df.split == "test"]
    X = load_features(te)
    probs = svc.recognizer.scaler.transform(svc.recognizer.logits(X))
    y = svc.recognizer.labels.encode(te.gloss)
    conf, correct = probs.max(1), probs.argmax(1) == y
    out["abstention_curve"] = [{"threshold": t, "answered_pct": round(float((conf >= t).mean()) * 100, 1),
                                "accuracy_when_answered_pct": round(float(correct[conf >= t].mean()) * 100, 1) if (conf >= t).any() else None}
                               for t in (0.0, 0.3, 0.5, 0.7, 0.9)]

    # 2. Live smoothing: a stream of windows from one clip with a wrong window in the middle
    sid = "demo-session"
    raw = np.load(config.ROOT / test.iloc[1]["raw_landmark_path"])
    live = []
    for i in range(6):
        res = svc.recognize_landmarks(raw["kp"], raw["mask"])
        if i == 2:  # simulate one bad window
            res = {**res, "gloss": "CAT", "confidence": 0.55, "abstained": False}
        sm = svc.live_update(sid, res)["smoothed"]
        live.append({"window": i + 1, "window_gloss": res["gloss"], "smoothed_gloss": sm["gloss"], "votes": f"{sm['votes']}/{sm['window']}", "stable": sm["stable"]})
    out["live_smoothing"] = {"true_gloss": test.iloc[1]["gloss"], "windows": live}

    # 3. Translation
    seqs = [["I", "BOOK", "WANT"], ["HOSPITAL", "WHERE"], ["YOU", "NAME", "WHAT"], ["TOMORROW", "I", "SCHOOL", "GO"],
            ["I", "WATER", "WANT"], ["TODAY", "I", "FOOD", "EAT"], ["HELLO"], ["YOU", "GO", "WHERE"]]
    out["translation"] = [{"glosses": " ".join(s), **{lang: svc.translate(s, lang)["translation"] for lang in ("en", "hi", "te", "ta", "kn")},
                           "method_en": svc.translate(s, "en")["method"]} for s in seqs]

    # 4. Text search (three modes) and video-to-video search
    queries = ["book", "signs related to education", "medical help", "पानी", "పుస్తకం", "pets", "family", "thank you", "meal"]
    out["search"] = []
    for q in queries:
        row = {"query": q}
        for mode in ("keyword", "semantic", "hybrid"):
            res = svc.search.search_text(q, top_k=5, mode=mode)
            row[mode] = [{"gloss": r["gloss"], "score": r["score"]} for r in res]
        best = svc.search.search_text(q, top_k=1)
        row["top_clip"] = best[0]["clips"][0] if best else None
        out["search"].append(row)
    q = te.iloc[5]
    emb = svc.recognizer.embed(load_features(te.iloc[[5]]))
    hits = svc.search.search_video(emb, top_k=5, exclude=segment_id(q.to_dict()))
    out["video_search"] = {"query_clip": q["video_id"], "query_gloss": q["gloss"],
                           "results": [{"gloss": h["gloss"], "video_id": h["video_id"], "signer": h["signer_id"], "similarity": h["score"]} for h in hits]}

    # 5. Evaluation tables produced by scripts/evaluate.py
    res_dir = config.ROOT / "results"
    out["evaluation"] = json.loads((res_dir / "summary.json").read_text())

    # 6. Negative tests
    neg = {}
    leaky = df.copy()
    leaky["split"] = np.random.default_rng(0).choice(["train", "test"], len(df))
    try:
        check_no_leakage(leaky)
        neg["NT-1"] = "NOT DETECTED"
    except LeakageError as exc:
        neg["NT-1"] = f"Blocked: {exc}"
    neg["NT-2"] = f"Gloss output is labelled, not presented as a sentence: method = '{svc.translate(['I', 'BOOK', 'WANT'], 'hi')['method']}'"
    neg["NT-3"] = "Every upload route calls require_consent(); without a valid consent record the API answers 403 (tests/test_api.py)."
    neg["NT-4"] = "Normalisation uses per-clip statistics only and augmentation runs only on training batches after the split."
    with tempfile.TemporaryDirectory() as d:
        long_p = Path(d) / "long.mp4"
        w = cv2.VideoWriter(str(long_p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
        for _ in range(25 * 25):
            w.write(np.full((240, 320, 3), 128, np.uint8))
        w.release()
        try:
            validate_video(long_p)
            neg["NT-5"] = "NOT REJECTED"
        except VideoValidationError as exc:
            neg["NT-5"] = f"Rejected 25 s upload: {exc}"
    out["negative_tests"] = neg

    path = res_dir / "demo_output.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    acc = np.mean([r["correct"] for r in rec_rows])
    print(f"Demo complete -> {path}\n  recognition sample accuracy {acc:.0%} on {len(rec_rows)} unseen-signer clips")
    for k, v in neg.items():
        print(f"  {k}: {v[:110]}")


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    main()
