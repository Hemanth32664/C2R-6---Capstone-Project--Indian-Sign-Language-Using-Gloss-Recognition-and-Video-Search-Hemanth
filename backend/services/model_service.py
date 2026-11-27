"""Loads models once and exposes recognition, translation and search to the API.

Framework-independent (no FastAPI imports) so it can be unit-tested directly.

Degraded mode: if the preferred deep model cannot be loaded (no PyTorch, missing files, out of memory),
the service falls back to the next available bundle (e.g. the scikit-learn baseline) and reports
`degraded=True`, so results are labelled instead of silently changing quality.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml import config
from ml.data.dataset import load_videos
from ml.inference.predict import LiveSmoother, Recognizer
from search.search import SearchEngine
from translation.gloss_dictionary import LANGUAGES, GlossDictionary

PREFERENCE = ("transformer", "fusion", "lstm", "rgb", "logreg")


def _bundle_rank(path: Path) -> tuple:
    cfg = json.loads((path / "config.json").read_text())
    metrics_path = path / "metrics.json"
    m = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    if m.get("split_mode") == "random":
        return (99, 0, 0)  # never serve a model trained on a leaky split
    if m.get("split_mode") == "personal":
        return (-1, 0, 0)  # a model the user trained on their own recordings is preferred
    name = cfg.get("model", "")
    pref = PREFERENCE.index(name) if name in PREFERENCE else len(PREFERENCE)
    # serve the most accurate model on the validation split; the preference order only breaks ties
    return (0, -round(m.get("val", {}).get("top1_accuracy", 0), 3), pref)


class ModelService:
    def __init__(self, models_dir: Path = config.MODELS_DIR, preferred: str | None = None):
        self.models_dir = Path(models_dir)
        self.preferred = preferred or os.environ.get("LANG70_MODEL_DIR")
        self.recognizer: Recognizer | None = None
        self.degraded = False
        self.load_errors: list[str] = []
        self._extractor = None
        self.extractor_error: str | None = None
        self._lock = threading.Lock()
        self.live_sessions: dict[str, LiveSmoother] = defaultdict(LiveSmoother)
        self.dictionary = GlossDictionary()
        self.translator = None
        self.search: SearchEngine | None = None
        self.started = time.time()
        self.load()

    # ------------------------------------------------------------------ loading
    def candidate_bundles(self) -> list[Path]:
        if self.preferred:
            return [Path(self.preferred)]
        bundles = [p.parent for p in self.models_dir.glob("*/config.json") if p.parent.name != "gloss2text"]
        return sorted(bundles, key=_bundle_rank)

    def load(self) -> None:
        candidates = self.candidate_bundles()
        for i, bundle in enumerate(candidates):
            try:
                if _bundle_rank(bundle)[0] == 99:
                    continue
                self.recognizer = Recognizer(bundle)
                self.degraded = i > 0
                break
            except Exception as exc:  # noqa: BLE001 - try the next bundle, record why
                self.load_errors.append(f"{bundle.name}: {type(exc).__name__}: {exc}")
        try:
            from translation.seq2seq import Seq2SeqTranslator
            if Seq2SeqTranslator.available():
                self.translator = Seq2SeqTranslator()
        except Exception as exc:  # noqa: BLE001
            self.load_errors.append(f"gloss2text: {exc}")
        try:
            self._build_search(load_videos())
        except FileNotFoundError as exc:
            self.load_errors.append(f"search: {exc}")

    def _build_search(self, videos) -> None:
        from ml import custom_signs
        active = config.active_signs()
        if active is None:  # full vocabulary: every sign with a library video, plus words added by users
            active = set(videos["gloss"].astype(str).str.upper()) | custom_signs.glosses()
        vocab = sorted(g for g in active if g in self.dictionary or g in set(videos["gloss"].astype(str).str.upper()))
        old = self.search
        self.search = SearchEngine(videos, self.dictionary, vocabulary=vocab)
        weights_path = config.INDEX_DIR / "search_weights.json"
        if weights_path.exists():
            self.search.weights = json.loads(weights_path.read_text())
        if old is not None and old.video_index is not None:
            self.search.video_index = old.video_index
        else:
            self.search.load_video_index(config.INDEX_DIR / "video")

    def refresh_vocabulary(self) -> None:
        """Reload the dictionary and search vocabulary after a custom word was added or removed."""
        with self._lock:
            self.dictionary = GlossDictionary()
            if self.search is not None:
                self._build_search(self.search.segments)
            if self.recognizer is not None:  # re-apply the active-sign restriction
                self.recognizer = Recognizer(self.recognizer.bundle_dir)

    @property
    def extractor(self):
        """MediaPipe extractor, created on first use (it is slow to start and may be unavailable)."""
        if self._extractor is None and self.extractor_error is None:
            try:
                from ml.preprocessing.landmarks import LandmarkExtractor
                self._extractor = LandmarkExtractor()
            except Exception as exc:  # noqa: BLE001
                self.extractor_error = str(exc)
        return self._extractor

    def reload(self, bundle_dir: str | Path | None = None) -> str:
        """Swap in a newly trained model without restarting the server."""
        new = Recognizer(bundle_dir) if bundle_dir else None
        if new is None:
            self.recognizer = None
            self.load()
        else:
            self.recognizer, self.degraded = new, False
        return self.recognizer.version if self.recognizer else "none"

    def close(self) -> None:
        """Release MediaPipe graphs (call on application shutdown, before the interpreter exits)."""
        if self._extractor is not None:
            self._extractor.close()
            self._extractor = None

    def status(self) -> dict:
        return {
            "recognizer": self.recognizer.version if self.recognizer else None,
            "trained_on": (self.recognizer.datasets if self.recognizer else []),
            "degraded_mode": self.degraded,
            "landmark_extractor": getattr(self._extractor, "backend", None) or ("unavailable: " + self.extractor_error
                                                                                  if self.extractor_error else "not loaded yet"),
            "translator": "seq2seq" if self.translator else "rule-based dictionary",
            "search_library_clips": int(len(self.search.segments)) if self.search else 0,
            "active_signs": len(config.active_signs() or []) or "all",
            "video_index": (self.search.video_index.backend if self.search and self.search.video_index else None),
            "text_encoder": self.search.encoder.model_name if self.search else None,
            "load_errors": self.load_errors,
            "uptime_s": round(time.time() - self.started, 1),
        }

    # ------------------------------------------------------------------ recognition
    def _require_recognizer(self) -> Recognizer:
        if self.recognizer is None:
            raise RuntimeError("No recognition model is loaded. Train one with scripts/train.py. " + "; ".join(self.load_errors))
        return self.recognizer

    def _require_extractor(self):
        ext = self.extractor
        if ext is None:
            raise RuntimeError(f"Landmark extraction unavailable: {self.extractor_error}")
        return ext

    def recognize_video(self, path: str | Path, return_landmarks: bool = False) -> dict:
        rec, ext = self._require_recognizer(), self._require_extractor()
        with self._lock:  # MediaPipe graphs are not thread-safe
            result = rec.predict_video(path, ext, return_landmarks=return_landmarks)
        return self._decorate(result)

    def _decorate(self, result: dict) -> dict:
        result["degraded_mode"] = self.degraded
        result["translations"] = self.dictionary.translate_gloss(result["gloss"])["translations"]
        if result["abstained"]:
            result["display_gloss"] = None  # the UI must not show an abstained guess as the answer
        else:
            result["display_gloss"] = result["gloss"]
        return result

    def recognize_landmarks(self, kp: np.ndarray, mask: np.ndarray | None = None) -> dict:
        rec = self._require_recognizer()
        kp = np.asarray(kp, dtype=np.float32)
        if kp.ndim != 3 or kp.shape[1:] != (config.N_KEYPOINTS, config.N_COORDS):
            raise ValueError(f"landmarks must have shape [frames, {config.N_KEYPOINTS}, 3]")
        if mask is None:
            mask = np.abs(kp).sum(axis=2) > 0
        return self._decorate(rec.predict_landmarks(kp, np.asarray(mask, dtype=bool)))

    def live_update(self, session_id: str, result: dict) -> dict:
        smooth = self.live_sessions[session_id].update(result["gloss"], result["confidence"], result["abstained"])
        return {"window_result": result, "smoothed": smooth}

    def embed_video(self, path: str | Path) -> tuple[np.ndarray, float]:
        """Embedding of a query video plus its hand-detection rate (a quality signal for the caller)."""
        from ml.preprocessing.landmarks import hand_detection_rate

        rec, ext = self._index_recognizer(), self._require_extractor()
        with self._lock:
            kp, mask = ext.extract_video(path)
        return rec.embed(rec.features(kp, mask))[0], hand_detection_rate(mask)

    def _index_recognizer(self) -> Recognizer:
        """The model the video index was built with: embeddings of different models are not comparable, so
        video search keeps using it even when another model serves recognition."""
        rec = self._require_recognizer()
        meta = config.INDEX_DIR / "video" / "model.json"
        try:
            name = json.loads(meta.read_text())["model"].split(":", 1)[-1]
        except (OSError, ValueError, KeyError):
            return rec
        if name == rec.bundle_dir.name:
            return rec
        cached = getattr(self, "_index_rec", None)
        if cached is None or cached.bundle_dir.name != name:
            bundle = config.MODELS_DIR / name
            if not (bundle / "config.json").exists():
                return rec
            self._index_rec = cached = Recognizer(bundle)
        return cached

    # ------------------------------------------------------------------ translation
    def translate(self, glosses: list[str], target_language: str = "en") -> dict:
        if target_language not in LANGUAGES:
            raise ValueError(f"target_language must be one of {list(LANGUAGES)}")
        if not glosses:
            raise ValueError("glosses must not be empty")
        if self.translator is not None and target_language == "en":
            return self.translator.translate(glosses)
        return self.dictionary.translate_sequence(glosses, target_language)
