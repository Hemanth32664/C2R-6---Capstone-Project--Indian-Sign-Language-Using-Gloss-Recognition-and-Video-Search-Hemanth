"""Landmark "views" that make training match what a desk webcam sees.

* drop_lower_body: hips/knees/feet are off-screen at a webcam, so webcam models ignore them everywhere.
* webcam_view: simulate a waist-up 4:3 or 16:9 crop of a full-body INCLUDE video, then the browser's 16:9 rescale.
* recording_variant: a varied copy of a user's own recording (the sign off-centre in the window, hands lost for a
  stretch of frames, slightly faster/slower) - the situations that break live recognition.
"""
from __future__ import annotations

import numpy as np

from ml import config

SRC_W, SRC_H = 1920.0, 1080.0
TRAIN_ASPECT = 1080 / 1920
LOWER_BODY = list(range(23, 33))            # BlazePose hips, knees, ankles, feet
L_HAND = slice(config.N_POSE, config.N_POSE + config.N_HAND)
R_HAND = slice(config.N_POSE + config.N_HAND, config.N_KEYPOINTS)


def drop_lower_body(kp: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kp, mask = kp.copy(), mask.copy()
    kp[:, LOWER_BODY] = 0.0
    mask[:, LOWER_BODY] = False
    return kp, mask


def full_view(kp, mask):
    return drop_lower_body(kp, mask)


def webcam_view(kp: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a desk webcam: a waist-up crop of the 1920x1080 frame, then the browser's 16:9 rescaling."""
    px = kp[..., 0] * SRC_W
    py = kp[..., 1] * SRC_H
    ok = mask[:, 11] & mask[:, 12]
    if not ok.any():
        return drop_lower_body(kp, mask)
    sh_y = np.median((py[ok, 11] + py[ok, 12]) / 2)
    sh_x = np.median((px[ok, 11] + px[ok, 12]) / 2)
    sw = np.median(np.abs(px[ok, 11] - px[ok, 12]))
    nose_y = np.median(py[mask[:, 0], 0]) if mask[:, 0].any() else sh_y - 0.9 * sw
    top = nose_y - rng.uniform(0.7, 1.4) * sw
    bottom = sh_y + rng.uniform(0.9, 2.4) * sw
    h = bottom - top
    w = h * rng.choice([4 / 3, 16 / 9])
    x0 = sh_x - w / 2 + rng.uniform(-0.12, 0.12) * w
    out = kp.copy()
    out[..., 0] = (px - x0) / w
    out[..., 1] = (py - top) / h * ((h / w) / TRAIN_ASPECT)
    out[..., 2] = kp[..., 2] * (SRC_W / w)
    m = mask.copy()
    for sl in (L_HAND, R_HAND):
        inside = ((out[:, sl, 0] >= 0) & (out[:, sl, 0] <= 1) & (out[:, sl, 1] >= 0)
                  & (out[:, sl, 1] <= (h / w) / TRAIN_ASPECT)).mean(axis=1)
        m[inside < 0.5, sl] = False
    out[~m] = 0.0
    return drop_lower_body(out, m)


def recording_variant(kp: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A varied copy of a webcam recording (already in browser/16:9 geometry)."""
    kp, mask = kp.copy(), mask.copy()
    T = len(kp)
    # the sign off-centre in a live window: shift it by up to 30% and pad with the still edge frame
    shift = int(rng.uniform(-0.3, 0.3) * T)
    if shift > 0:
        kp = np.concatenate([np.repeat(kp[:1], shift, 0), kp[:-shift]])
        mask = np.concatenate([np.repeat(mask[:1], shift, 0), mask[:-shift]])
    elif shift < 0:
        kp = np.concatenate([kp[-shift:], np.repeat(kp[-1:], -shift, 0)])
        mask = np.concatenate([mask[-shift:], np.repeat(mask[-1:], -shift, 0)])
    # hand tracking lost for a stretch of frames (as seen live: hands found in only 16-80% of frames)
    for sl in (L_HAND, R_HAND):
        if rng.random() < 0.5:
            n = int(rng.uniform(0.1, 0.4) * T)
            s = rng.integers(0, max(1, T - n))
            mask[s:s + n, sl] = False
            kp[s:s + n, sl] = 0.0
    # speed: drop or repeat frames
    idx = np.clip(np.round(np.linspace(0, T - 1, int(T * rng.uniform(0.8, 1.2)))).astype(int), 0, T - 1)
    return drop_lower_body(kp[idx], mask[idx])
