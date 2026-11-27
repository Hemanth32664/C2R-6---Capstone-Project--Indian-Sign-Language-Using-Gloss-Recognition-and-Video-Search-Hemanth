"""Video validation and frame sampling (OpenCV)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from ml import config


class VideoValidationError(ValueError):
    """Raised when an input video cannot be safely processed."""


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration: float

    def to_dict(self) -> dict:
        return asdict(self)


def probe_video(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.exists():
        raise VideoValidationError(f"File not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoValidationError("Video could not be opened (unsupported codec or corrupt file).")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if frame_count <= 0:  # some webm/streamed files report 0 -> count manually
        frame_count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            frame_count += 1
    cap.release()
    if fps <= 0 or fps > 240:
        fps = 25.0  # sensible default when the container has no fps metadata
    return VideoInfo(str(path), float(fps), frame_count, width, height, frame_count / fps)


def validate_video(path: str | Path, max_seconds: float | None = None) -> VideoInfo:
    """Check extension, size, readability, length and resolution before processing."""
    path = Path(path)
    if path.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise VideoValidationError(f"Unsupported file type '{path.suffix}'. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}")
    if path.exists() and path.stat().st_size > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise VideoValidationError(f"File larger than {config.MAX_UPLOAD_MB} MB.")
    info = probe_video(path)
    max_seconds = config.MAX_VIDEO_SECONDS if max_seconds is None else max_seconds
    if info.frame_count < config.MIN_FRAMES:
        raise VideoValidationError(f"Video too short ({info.frame_count} frames); need at least {config.MIN_FRAMES}.")
    if info.duration > max_seconds:
        raise VideoValidationError(f"Video is {info.duration:.1f}s; maximum allowed is {max_seconds:.0f}s.")
    if min(info.width, info.height) < 120:
        raise VideoValidationError("Resolution too low (minimum 120 px on the short side).")
    return info


def read_frames(path: str | Path, max_side: int = 640) -> list[np.ndarray]:
    """Read every frame as RGB, downscaled so the longer side is at most `max_side`."""
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def uniform_indices(n_total: int, n_out: int) -> np.ndarray:
    """Evenly spaced frame indices; repeats frames when the clip is shorter than n_out."""
    if n_total <= 0:
        raise ValueError("n_total must be positive")
    return np.linspace(0, n_total - 1, n_out).round().astype(int)
