"""Model 0: classical baseline on pooled landmark statistics (scikit-learn).

Needs no GPU or PyTorch, trains in seconds, and gives a floor that the deep models must beat.
It also lets the whole platform run on a laptop when PyTorch is unavailable.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def pooled_features(X: np.ndarray) -> np.ndarray:
    """[N, T, D] -> [N, 5D]: mean, std, min, max and mean absolute velocity over time."""
    X = np.asarray(X, dtype=np.float32)
    vel = np.abs(np.diff(X, axis=1)).mean(axis=1)
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1), vel], axis=1)


class PooledLogReg:
    name = "pooled-logreg"

    def __init__(self, C: float = 1.0, max_iter: int = 2000):
        self.pipe = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=max_iter)),
        ])
        self.n_classes = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PooledLogReg":
        self.pipe.fit(pooled_features(X), y)
        self.n_classes = int(y.max()) + 1
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        """Decision scores expanded to all classes (classes absent from training get -inf-like scores)."""
        scores = self.pipe.decision_function(pooled_features(X))
        if scores.ndim == 1:  # binary case
            scores = np.stack([-scores, scores], axis=1)
        full = np.full((len(X), self.n_classes), -1e4, dtype=np.float64)
        full[:, self.pipe.named_steps["clf"].classes_] = scores
        return full

    def embed(self, X: np.ndarray) -> np.ndarray:
        """Standardised pooled features, used as the video embedding for search."""
        return self.pipe.named_steps["scale"].transform(pooled_features(X)).astype(np.float32)

    def save(self, path: str | Path) -> None:
        joblib.dump({"pipe": self.pipe, "n_classes": self.n_classes}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PooledLogReg":
        obj = cls()
        d = joblib.load(path)
        obj.pipe, obj.n_classes = d["pipe"], d["n_classes"]
        return obj
