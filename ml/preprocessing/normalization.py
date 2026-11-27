"""Landmark cleaning, normalisation, resampling and augmentation.

Input  : keypoints [T, 75, 3] + mask [T, 75] from ml.preprocessing.landmarks
Output : features  [NUM_FRAMES, 225] float32 ready for the models
"""
from __future__ import annotations

import numpy as np

from ml import config


def interpolate_missing(kp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Linearly fill keypoints that were not detected in some frames.

    A keypoint never detected in the whole clip stays 0 (after normalisation it sits at the body centre).
    """
    kp = kp.astype(np.float32).copy()
    t = np.arange(kp.shape[0])
    for j in range(kp.shape[1]):
        present = mask[:, j]
        if present.all() or not present.any():
            if not present.any():
                kp[:, j] = 0.0
            continue
        for c in range(kp.shape[2]):
            kp[~present, j, c] = np.interp(t[~present], t[present], kp[present, j, c])
    return kp


def body_reference(kp: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre = median shoulder midpoint over the clip; scale = median shoulder width.

    Using clip-level (not per-frame) statistics keeps the signer's motion relative to the body,
    while removing camera distance and position.
    """
    ls, rs = config.LEFT_SHOULDER, config.RIGHT_SHOULDER
    ok = mask[:, ls] & mask[:, rs]
    if ok.any():
        mid = (kp[ok, ls] + kp[ok, rs]) / 2.0
        width = np.linalg.norm(kp[ok, ls, :2] - kp[ok, rs, :2], axis=1)
        centre = np.median(mid, axis=0)
        scale = float(np.median(width))
    else:  # no pose detected: fall back to the centroid / spread of whatever was detected
        pts = kp[mask] if mask.any() else kp.reshape(-1, 3)
        centre = pts.mean(axis=0)
        scale = float(pts[:, :2].std() * 2) if len(pts) > 1 else 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return centre.astype(np.float32), scale


def normalize(kp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """x' = (x - centre) / scale for every keypoint (z is scaled the same way)."""
    filled = interpolate_missing(kp, mask)
    centre, scale = body_reference(filled, mask)
    out = (filled - centre) / scale
    never_seen = ~mask.any(axis=0)
    out[:, never_seen] = 0.0
    return out.astype(np.float32)


def resample(seq: np.ndarray, n_frames: int = config.NUM_FRAMES) -> np.ndarray:
    """Linear interpolation along time to exactly n_frames (works for up- and down-sampling)."""
    T = seq.shape[0]
    if T == n_frames:
        return seq.astype(np.float32)
    src = np.linspace(0, T - 1, n_frames)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo).reshape(-1, *([1] * (seq.ndim - 1)))
    return ((1 - w) * seq[lo] + w * seq[hi]).astype(np.float32)


def to_features(kp: np.ndarray, mask: np.ndarray, n_frames: int = config.NUM_FRAMES) -> np.ndarray:
    """Full preprocessing: fill gaps -> normalise -> resample -> flatten to [n_frames, 225]."""
    if kp.ndim != 3 or kp.shape[1:] != (config.N_KEYPOINTS, config.N_COORDS):
        raise ValueError(f"Expected keypoints [T, {config.N_KEYPOINTS}, 3], got {kp.shape}")
    norm = normalize(kp, mask)
    return resample(norm, n_frames).reshape(n_frames, config.FEATURE_DIM)


# ---------------------------------------------------------------- augmentation
# Applied ONLY to training data, after the split, so no information leaks across partitions.
# Horizontal flipping is deliberately NOT included: mirroring can change the meaning of an ISL sign.

def augment(features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random, label-preserving perturbations of a [T, 225] feature sequence."""
    T = features.shape[0]
    seq = features.reshape(T, config.N_KEYPOINTS, config.N_COORDS).copy()

    # temporal crop + speed change: take a random 80-100% window and stretch it back to T
    win = int(T * rng.uniform(0.8, 1.0))
    start = rng.integers(0, T - win + 1)
    seq = resample(seq[start:start + win], T)

    # frame dropping: duplicate the previous frame for ~10% of frames
    drop = rng.random(T) < 0.1
    drop[0] = False
    for i in np.where(drop)[0]:
        seq[i] = seq[i - 1]

    # small in-plane rotation, scale and shift (body-normalised units)
    angle = np.deg2rad(rng.uniform(-10, 10))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    seq[..., :2] = seq[..., :2] @ rot.T
    seq *= rng.uniform(0.9, 1.1)
    seq[..., :2] += rng.normal(0, 0.05, size=2).astype(np.float32)

    # landmark jitter
    seq += rng.normal(0, 0.01, size=seq.shape).astype(np.float32)
    return seq.reshape(T, config.FEATURE_DIM).astype(np.float32)
