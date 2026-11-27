"""MediaPipe landmark extraction: video -> array [T, 75, 3] + presence mask [T, 75].

Layout per frame (see ml/config.py): 33 pose + 21 left-hand + 21 right-hand keypoints.

Two MediaPipe APIs exist and this module supports both:
  * Legacy `mp.solutions.holistic` (mediapipe <= 0.10.14). The AI4Bharat INCLUDE code uses this.
  * Tasks API (`mp.tasks.vision.PoseLandmarker` + `HandLandmarker`), the only API in
    mediapipe >= 0.10.3x, where `mp.solutions` was removed. It needs .task model files;
    download them with `python scripts/download_mediapipe_models.py`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ml import config
from ml.preprocessing.video import read_frames, uniform_indices

MODEL_DIR = Path(os.environ.get("LANG70_MEDIAPIPE_DIR", config.DATA_DIR / "mediapipe_models"))
POSE_MODEL = MODEL_DIR / "pose_landmarker_full.task"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"


class LandmarkExtractorUnavailable(RuntimeError):
    pass


def _legacy_available() -> bool:
    try:
        import mediapipe as mp
        return hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic")
    except ImportError:
        return False


class LandmarkExtractor:
    """Extract pose + hand landmarks from RGB frames."""

    def __init__(self, backend: str = "auto"):
        try:
            import mediapipe as mp  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise LandmarkExtractorUnavailable("mediapipe is not installed: pip install mediapipe") from exc
        if backend == "auto":
            backend = "legacy" if _legacy_available() else "tasks"
        self.backend = backend
        self._closed = False
        if backend == "legacy":
            import mediapipe as mp
            self._holistic = mp.solutions.holistic.Holistic(
                static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
        elif backend == "tasks":
            self._init_tasks()
        else:
            raise ValueError(f"Unknown backend {backend}")

    # ---------------- Tasks API ----------------
    def _init_tasks(self) -> None:
        if not POSE_MODEL.exists() or not HAND_MODEL.exists():
            raise LandmarkExtractorUnavailable(
                f"MediaPipe Tasks models missing in {MODEL_DIR}. Run: python scripts/download_mediapipe_models.py "
                "(or install mediapipe==0.10.14 to use the legacy Holistic API)."
            )
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._vision = vision
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
        )
        self._hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
            )
        )
        self._ts = 0  # Tasks VIDEO mode needs strictly increasing timestamps across calls

    def _frame_tasks(self, rgb: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
        import mediapipe as mp

        kp = np.zeros((config.N_KEYPOINTS, 3), dtype=np.float32)
        mask = np.zeros(config.N_KEYPOINTS, dtype=bool)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self._ts += max(1, int(1000 / max(fps, 1)))
        pose = self._pose.detect_for_video(image, self._ts)
        if pose.pose_landmarks:
            pts = pose.pose_landmarks[0]
            kp[config.POSE_SLICE] = [[p.x, p.y, p.z] for p in pts[: config.N_POSE]]
            mask[config.POSE_SLICE] = True
        hands = self._hands.detect_for_video(image, self._ts)
        for lms, handed in zip(hands.hand_landmarks, hands.handedness):
            label = handed[0].category_name.lower()  # "left" / "right" as reported by MediaPipe
            sl = config.LEFT_HAND_SLICE if label == "left" else config.RIGHT_HAND_SLICE
            kp[sl] = [[p.x, p.y, p.z] for p in lms[: config.N_HAND]]
            mask[sl] = True
        return kp, mask

    # ---------------- Legacy Holistic ----------------
    def _frame_legacy(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kp = np.zeros((config.N_KEYPOINTS, 3), dtype=np.float32)
        mask = np.zeros(config.N_KEYPOINTS, dtype=bool)
        res = self._holistic.process(rgb)
        for lms, sl in (
            (res.pose_landmarks, config.POSE_SLICE),
            (res.left_hand_landmarks, config.LEFT_HAND_SLICE),
            (res.right_hand_landmarks, config.RIGHT_HAND_SLICE),
        ):
            if lms is not None:
                n = sl.stop - sl.start
                kp[sl] = [[p.x, p.y, p.z] for p in lms.landmark[:n]]
                mask[sl] = True
        return kp, mask

    def extract_frames(self, frames: list[np.ndarray], fps: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
        kps, masks = [], []
        for rgb in frames:
            kp, m = self._frame_legacy(rgb) if self.backend == "legacy" else self._frame_tasks(rgb, fps)
            kps.append(kp)
            masks.append(m)
        return np.stack(kps), np.stack(masks)

    def extract_video(self, path: str | Path, max_frames: int = 64, fps: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
        """Extract landmarks from at most `max_frames` evenly spaced frames of a video."""
        frames = read_frames(path)
        if not frames:
            raise ValueError(f"No frames could be read from {path}")
        if len(frames) > max_frames:
            frames = [frames[i] for i in uniform_indices(len(frames), max_frames)]
        return self.extract_frames(frames, fps=fps)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            if self.backend == "legacy":
                self._holistic.close()
            else:
                self._pose.close()
                self._hands.close()
        except (RuntimeError, TypeError):  # MediaPipe already torn down at interpreter exit
            pass


def hand_detection_rate(mask: np.ndarray) -> float:
    """Fraction of frames where at least one hand was detected (a quality gate)."""
    hands = mask[:, config.LEFT_HAND_SLICE].any(axis=1) | mask[:, config.RIGHT_HAND_SLICE].any(axis=1)
    return float(hands.mean()) if len(hands) else 0.0


MIN_SHOULDER_WIDTH = 0.02  # in image-relative units; a real upper body is far wider than this


def body_visibility_rate(kp: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of frames with both shoulders detected at a plausible distance apart.

    Catches inputs that are not a person in front of the camera (all points identical, an empty
    frame, corrupted landmark files), which would otherwise be normalised into meaningless values.
    """
    if len(kp) == 0:
        return 0.0
    ls, rs = config.LEFT_SHOULDER, config.RIGHT_SHOULDER
    width = np.linalg.norm(kp[:, ls, :2] - kp[:, rs, :2], axis=1)
    ok = mask[:, ls] & mask[:, rs] & np.isfinite(width) & (width >= MIN_SHOULDER_WIDTH)
    return float(ok.mean())
