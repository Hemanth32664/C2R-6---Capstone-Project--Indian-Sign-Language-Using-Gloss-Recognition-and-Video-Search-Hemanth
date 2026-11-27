"""Inference: load a trained bundle and recognise glosses from features, landmarks or videos."""
from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import numpy as np

from ml import config
from ml.data.dataset import LabelMap
from ml.models.factory import build_model
from ml.preprocessing.landmarks import body_visibility_rate, hand_detection_rate
from ml.preprocessing.normalization import to_features
from ml.preprocessing.video import validate_video
from ml.training.calibration import TemperatureScaler

MIN_HAND_RATE = 0.3   # quality gate: below this the hands are not visible enough to recognise a sign
LOWER_BODY = list(range(23, 33))   # BlazePose hips, knees, ankles, feet
MIN_BODY_RATE = 0.3   # quality gate: below this no upper body (shoulders) was seen, so it is not a person signing


class Recognizer:
    @staticmethod
    def _datasets_from_csv(path: str | None) -> list[str]:
        """Older bundles do not record their datasets: read them from the video list they were trained on."""
        if not path:
            return []
        p = Path(path) if Path(path).is_absolute() else config.ROOT / path
        try:
            import pandas as pd
            return sorted(pd.read_csv(p, usecols=["dataset"])["dataset"].dropna().astype(str).unique().tolist())
        except Exception:  # noqa: BLE001 - missing file or column: unknown
            return []

    def __init__(self, bundle_dir: str | Path):
        self.bundle_dir = Path(bundle_dir)
        cfg = json.loads((self.bundle_dir / "config.json").read_text())
        self.model_name = cfg["model"]
        self.version = f"{self.model_name}:{self.bundle_dir.name}"
        self.datasets = cfg.get("datasets") or self._datasets_from_csv(cfg.get("videos_csv"))
        self.labels = LabelMap.load(self.bundle_dir / "labels.json")
        self.scaler = TemperatureScaler.load(self.bundle_dir / "temperature.json")
        self.threshold = config.CONFIDENCE_THRESHOLD
        # models trained for webcams ignore the lower body (off-screen at a desk; see scripts/train_webcam_model.py)
        self.drop_lower_body = bool(cfg.get("drop_lower_body", False))
        active = config.active_signs()
        # indices of the model's classes that are active; None = no restriction (all active, or none overlap)
        idx = [i for i, g in enumerate(self.labels.glosses) if active is None or g in active]
        self.active_idx = np.array(idx) if active is not None and 0 < len(idx) < len(self.labels) else None
        self.active_glosses = [self.labels.glosses[i] for i in idx] if idx else list(self.labels.glosses)
        if self.model_name == "logreg":
            from ml.models.sklearn_baseline import PooledLogReg
            self.model = PooledLogReg.load(self.bundle_dir / "model.joblib")
            self._torch = False
        else:
            import torch
            self.model = build_model(self.model_name, cfg["n_classes"], **cfg.get("model_kwargs", {}))
            self.model.load_state_dict(torch.load(self.bundle_dir / "model.pt", map_location="cpu"))
            self.model.eval()
            self._torch = True

    # ------------------------------------------------------------------ core
    def logits(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        if not self._torch:
            return self.model.logits(X)
        import torch
        with torch.no_grad():
            return self.model(torch.from_numpy(X)).numpy()

    def embed(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        if not self._torch:
            return self.model.embed(X)
        import torch
        with torch.no_grad():
            return self.model.embed(torch.from_numpy(X)).numpy()

    def predict_features(self, features: np.ndarray, top_k: int = config.TOP_K) -> dict:
        probs = self.scaler.transform(self.logits(features))[0]
        mass = 1.0
        raw_top = self.labels.decode(int(np.argmax(probs)))
        if self.active_idx is not None:  # answer only with Sign-guide signs, renormalised among them
            keep = np.zeros_like(probs, dtype=bool)
            keep[self.active_idx] = True
            mass = float(probs[keep].sum())
            if mass > 1e-12:
                probs = np.where(keep, probs, 0.0) / mass
            else:  # the model gives the guide signs ~no probability: spread evenly so only guide signs can appear
                probs = keep / keep.sum()
        order = [int(i) for i in np.argsort(-probs, kind="stable")[:top_k] if probs[i] > 0]
        best = float(probs[order[0]])
        result = {
            "gloss": self.labels.decode(order[0]),
            "confidence": round(best, 4),
            "top_k": [[self.labels.decode(i), round(float(probs[i]), 4)] for i in order],
            "model": self.version,
            "calibrated": True,
            "abstained": best < self.threshold,
            "message": None,
            "active_mass": round(mass, 4),
            "raw_top": raw_top,   # the model's own best guess over all its classes (diagnostics only)
        }
        if mass < config.MIN_ACTIVE_MASS:
            result["abstained"] = True
            result["message"] = "This does not look like one of the signs in the Sign guide."
        elif result["abstained"]:
            result["message"] = "Unable to confidently recognise this sign - sent for human review."
        return result

    def features(self, kp: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Landmarks -> model input, with this bundle's preprocessing."""
        if self.drop_lower_body:
            kp, mask = kp.copy(), mask.copy()
            kp[:, LOWER_BODY] = 0.0
            mask[:, LOWER_BODY] = False
        return to_features(kp, mask)

    def predict_landmarks(self, kp: np.ndarray, mask: np.ndarray, top_k: int = config.TOP_K) -> dict:
        rate = hand_detection_rate(mask)
        body = body_visibility_rate(kp, mask)
        result = self.predict_features(self.features(kp, mask), top_k)
        result["hand_detection_rate"] = round(rate, 3)
        result["body_visibility_rate"] = round(body, 3)
        if body < MIN_BODY_RATE:
            result["abstained"] = True
            result["message"] = ("No person detected: shoulders were visible in only "
                                 f"{body:.0%} of frames. Sit facing the camera with your upper body in view.")
        elif rate < MIN_HAND_RATE:
            result["abstained"] = True
            result["message"] = f"Hands were visible in only {rate:.0%} of frames. Keep both hands in view while signing."
        return result

    def predict_video(self, path: str | Path, extractor, top_k: int = config.TOP_K,
                      return_landmarks: bool = False) -> dict:
        info = validate_video(path)
        kp, mask = extractor.extract_video(path, fps=info.fps)
        result = self.predict_landmarks(kp, mask, top_k)
        result["video"] = {k: v for k, v in info.to_dict().items() if k != "path"}
        if return_landmarks:
            result["_landmarks"] = (kp, mask)
        return result


class LiveSmoother:
    """Temporal smoothing for webcam recognition over sliding windows.

    Every window takes a slot in the last `size` windows; an abstained window ("not sure": no person,
    hands out of view, low confidence) takes an empty slot. The reported gloss is the
    confidence-weighted favourite of the confident slots, and it is `stable` (shown to the user) only
    while it holds a plain majority of ALL slots. One glitch is tolerated, but when the signer stops or
    leaves the camera the old sign disappears after a few windows instead of staying on screen.
    """

    def __init__(self, size: int = config.LIVE_WINDOW_VOTES):
        self.history: deque[tuple[str | None, float]] = deque(maxlen=size)

    def update(self, gloss: str, confidence: float, abstained: bool = False) -> dict:
        self.history.append((None, 0.0) if abstained else (gloss, confidence))
        weights: Counter = Counter()
        counts: Counter = Counter()
        for g, c in self.history:
            if g is not None:
                weights[g] += c
                counts[g] += 1
        if not weights:
            return {"gloss": None, "confidence": 0.0, "votes": 0, "window": len(self.history), "stable": False}
        best, w = weights.most_common(1)[0]
        stable = counts[best] > len(self.history) / 2
        return {"gloss": best, "confidence": round(w / counts[best], 4), "votes": counts[best],
                "window": len(self.history), "stable": stable}
