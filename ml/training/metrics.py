"""Recognition metrics: top-k accuracy, precision/recall/F1, confusion matrix, calibration (ECE),
bootstrap confidence intervals and per-signer breakdowns. Pure NumPy / scikit-learn."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    k = min(k, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y[:, None]).any(axis=1).mean()) if len(y) else 0.0


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE: average |accuracy - confidence| over confidence bins, weighted by bin size."""
    if len(y) == 0:
        return 0.0
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of accuracy."""
    if len(y_true) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    correct = (y_true == y_pred).astype(float)
    stats = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def classification_metrics(probs: np.ndarray, y: np.ndarray, n_classes: int | None = None) -> dict:
    n_classes = n_classes or probs.shape[1]
    pred = probs.argmax(axis=1)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, labels=np.arange(n_classes), average="macro", zero_division=0
    )
    lo, hi = bootstrap_ci(y, pred)
    return {
        "n": int(len(y)),
        "top1_accuracy": topk_accuracy(probs, y, 1),
        "top5_accuracy": topk_accuracy(probs, y, 5),
        "top1_ci95": [lo, hi],
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "ece": expected_calibration_error(probs, y),
    }


def per_group_accuracy(probs: np.ndarray, y: np.ndarray, groups) -> dict:
    groups = np.asarray(groups).astype(str)
    pred = probs.argmax(axis=1)
    return {g: float((pred[groups == g] == y[groups == g]).mean()) for g in sorted(set(groups))}


def confusion(probs: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    return confusion_matrix(y, probs.argmax(axis=1), labels=np.arange(n_classes))
