"""Temperature scaling (Guo et al., 2017): one scalar T fitted on the validation set so that
softmax(logits / T) gives better-calibrated confidence. Accuracy is unchanged."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from ml.training.metrics import softmax


def _nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    p = softmax(logits / T)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


class TemperatureScaler:
    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        if len(y) == 0:
            return self
        res = minimize_scalar(lambda logT: _nll(logits, y, float(np.exp(logT))), bounds=(-3, 3), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(logits, dtype=np.float64) / self.temperature)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"temperature": self.temperature}))

    @classmethod
    def load(cls, path: str | Path) -> "TemperatureScaler":
        p = Path(path)
        return cls(json.loads(p.read_text())["temperature"]) if p.exists() else cls(1.0)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """For models that only output probabilities (e.g. scikit-learn), log-probs act as logits."""
    return np.log(np.clip(probs, 1e-9, 1.0))
