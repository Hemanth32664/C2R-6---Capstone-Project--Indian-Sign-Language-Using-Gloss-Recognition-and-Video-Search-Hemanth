"""Produce every evaluation table and figure for the report into results/.

  1. Recognition model comparison (top-1, top-5, macro-F1, ECE, latency, size) on the signer-disjoint test set
  2. Signer leakage experiment (NT-1): random split vs signer-disjoint split for the same model
  3. Per-signer accuracy (signer-holdout behaviour)
  4. Search comparison: keyword vs semantic vs hybrid (weights tuned on validation queries, reported on test)
  5. Video-to-video retrieval (query = test clip, relevant = other clips of the same gloss)
  6. Gloss-to-English translation: chrF and exact match against data/metadata/translation_refs.csv
  7. Figures: confusion matrix and reliability diagram of the best model

    python scripts/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml import config  # noqa: E402
from ml.data.dataset import LabelMap, load_features, load_videos  # noqa: E402
from ml.inference.predict import Recognizer  # noqa: E402
from ml.training.metrics import confusion  # noqa: E402
from search.metrics import evaluate_rankings  # noqa: E402
from search.search import SearchEngine, segment_id  # noqa: E402
from translation.gloss_dictionary import GlossDictionary  # noqa: E402
from translation.metrics import chrf, exact_match  # noqa: E402

RESULTS = config.ROOT / "results"


def model_table() -> pd.DataFrame:
    rows = []
    for m in sorted(config.MODELS_DIR.glob("*/metrics.json")):
        d = json.loads(m.read_text())
        if "model" not in d or "test" not in d:  # e.g. data/models/gloss2text (translation, not a sign model)
            continue
        rows.append({
            "run": m.parent.name, "model": d["model"], "split": d["split_mode"],
            "top1": round(d["test"]["top1_accuracy"], 4), "top1_ci95": [round(x, 4) for x in d["test"]["top1_ci95"]],
            "top5": round(d["test"]["top5_accuracy"], 4), "macro_f1": round(d["test"]["macro_f1"], 4),
            "ece_before_cal": round(d["test_ece_before_calibration"], 4), "ece_after_cal": round(d["test"]["ece"], 4),
            "latency_ms": d["resources"]["latency_ms_per_clip"], "size_mb": d["resources"].get("model_mb"),
            "note": d.get("warning") or "",
        })
    return pd.DataFrame(rows)


def figures(model_dir: Path) -> None:
    probs = np.load(model_dir / "test_probs.npy")
    y = np.load(model_dir / "test_labels.npy")
    labels = LabelMap.load(model_dir / "labels.json").glosses
    cm = confusion(probs, y, len(labels))
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted gloss")
    ax.set_ylabel("True gloss")
    ax.set_title(f"Confusion matrix - {model_dir.name} (test split)")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    conf, correct = probs.max(1), probs.argmax(1) == y
    bins = np.linspace(0, 1, 11)
    centres, accs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            centres.append(conf[m].mean())
            accs.append(correct[m].mean())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.plot(centres, accs, "o-", label=model_dir.name)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability diagram (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "reliability_diagram.png", dpi=150)
    plt.close(fig)


def video_retrieval(model_dir: Path, df: pd.DataFrame, k: int = 5) -> dict:
    rec = Recognizer(model_dir)
    lib = df[df["landmark_path"].notna()].reset_index(drop=True)
    X = load_features(lib)
    emb = rec.embed(X)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    ids = np.array([segment_id(r) for r in lib.to_dict("records")])
    glosses = lib["gloss"].to_numpy()
    runs = []
    for i in np.where(lib["split"] == "test")[0]:
        sims = emb @ emb[i]
        sims[i] = -np.inf  # exclude the query clip itself
        order = np.argsort(-sims)[:50]
        relevant = set(ids[(glosses == glosses[i]) & (np.arange(len(ids)) != i)])
        runs.append((list(ids[order]), relevant))
    return evaluate_rankings(runs, k)


def translation_eval() -> dict:
    """Rule-based translator against human reference sentences (not written from the system output)."""
    refs = pd.read_csv(config.METADATA_DIR / "translation_refs.csv")
    d = GlossDictionary()
    hyps = [d.to_english(g.split()) for g in refs["glosses"]]
    rows = pd.DataFrame({"glosses": refs["glosses"], "output": hyps, "reference": refs["reference"]})
    rows.to_csv(RESULTS / "translation_outputs.csv", index=False)
    return {"n": len(rows), "chrF": round(chrf(hyps, list(refs["reference"])), 2),
            "exact_match": round(exact_match(hyps, list(refs["reference"])), 4)}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    table = model_table()
    if table.empty:
        raise SystemExit("No trained models. Run scripts/train.py first.")
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    print("\n== Recognition models (test set) ==\n" + table.to_string(index=False))

    main_split = "signer" if (table["split"] == "signer").any() else "official"
    signer = table[table["split"] == main_split]
    if signer.empty:
        raise SystemExit("No model trained on a signer-disjoint or official split.")
    best_run = signer.sort_values("top1", ascending=False).iloc[0]["run"]
    best_dir = config.MODELS_DIR / best_run
    figures(best_dir)

    leakage = []
    for model in table["model"].unique():
        s = table[(table["model"] == model) & (table["split"] == main_split)]
        r = table[(table["model"] == model) & (table["split"] == "random")]
        if len(s) and len(r):
            leakage.append({"model": model, f"{main_split}_split_top1": s.iloc[0]["top1"], "random_split_top1": r.iloc[0]["top1"],
                            "inflation_points": round(100 * (r.iloc[0]["top1"] - s.iloc[0]["top1"]), 2)})
    if leakage:
        print("\n== Signer leakage experiment (NT-1) ==\n" + pd.DataFrame(leakage).to_string(index=False))

    per_signer = json.loads((best_dir / "metrics.json").read_text()).get("per_signer_test_accuracy") or {}
    print("\n== Per-signer test accuracy (best model) ==\n" + json.dumps(per_signer, indent=1))

    df = load_videos()
    engine = SearchEngine(df)
    queries = pd.read_csv(config.METADATA_DIR / "search_queries.csv")
    val_q, test_q = queries[queries["split"] == "val"], queries[queries["split"] == "test"]
    tuned_w, _ = engine.tune_weights(val_q)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (config.INDEX_DIR / "search_weights.json").write_text(json.dumps(tuned_w))  # used by the API
    search_rows = []
    for mode in ("keyword", "semantic", "hybrid"):
        m = engine.evaluate(test_q, mode=mode, weights=tuned_w if mode == "hybrid" else None)
        search_rows.append({"method": mode, **{k: round(v, 4) for k, v in m.items()}})
    search_df = pd.DataFrame(search_rows)
    search_df.to_csv(RESULTS / "search_comparison.csv", index=False)
    print(f"\n== Text search (test queries, encoder={engine.encoder.model_name}, hybrid weights tuned on val: {tuned_w}) ==")
    print(search_df.to_string(index=False))

    v2v = video_retrieval(best_dir, df)
    print(f"\n== Video-to-video retrieval ({best_run}) ==\n" + json.dumps({k: round(v, 4) for k, v in v2v.items()}, indent=1))

    tr = translation_eval()
    print(f"\n== Gloss-to-English translation ({tr['n']} reference sentences) ==\n" + json.dumps(tr, indent=1))

    summary = {"translation": tr, "best_model": best_run, "main_split": main_split, "models": table.to_dict("records"), "leakage": leakage,
               "per_signer": per_signer, "search": search_rows, "search_weights": tuned_w,
               "text_encoder": engine.encoder.model_name, "video_retrieval": v2v,
               "datasets": sorted(df["dataset"].dropna().unique().tolist())}
    if "SYNTHETIC" in summary["datasets"]:
        summary["warning"] = "SYNTHETIC DATA: these numbers only show the pipeline runs. Do not report them."
        print("\n!! " + summary["warning"])
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved tables and figures to {RESULTS}")


if __name__ == "__main__":
    main()
