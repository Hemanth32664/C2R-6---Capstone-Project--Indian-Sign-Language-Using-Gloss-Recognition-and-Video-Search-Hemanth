"""Create a SYNTHETIC landmark dataset to test the whole pipeline without downloading real videos.

It imitates MediaPipe output: 33 body + 2x21 hand keypoints per frame, with gloss-specific hand
motions, signer-specific body size/position/speed/style, detection drop-outs and noise.

IMPORTANT: results on this data only prove that the code runs end to end. They say nothing about
real ISL recognition. Never report synthetic numbers as project results.

    python scripts/make_synthetic_data.py --signers 10 --reps 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml import config  # noqa: E402
from ml.data.dataset import save_videos, signer_disjoint_split  # noqa: E402
from ml.preprocessing.normalization import to_features  # noqa: E402

GLOSSES = ["BOOK", "SCHOOL", "TEACHER", "STUDENT", "HOSPITAL", "DOCTOR", "WATER", "FOOD", "HOUSE", "MOTHER",
           "FATHER", "DOG", "CAT", "HELLO", "THANK_YOU", "READ", "I", "WANT", "WHERE", "NAME", "YOU", "WHAT",
           "GOOD", "EAT"]


def base_skeleton(rng: np.random.Generator) -> np.ndarray:
    """A neutral upper-body pose in normalised image coordinates (x right, y down)."""
    pose = np.zeros((config.N_POSE, 3), np.float32)
    pose[:, 0], pose[:, 1] = 0.5, 0.5
    pose[0] = [0.5, 0.25, 0]                            # nose
    pose[1:11, :2] = [0.5, 0.25] + rng.normal(0, 0.02, (10, 2))  # face points
    pose[11], pose[12] = [0.62, 0.42, 0], [0.38, 0.42, 0]  # shoulders (left, right as seen by MediaPipe)
    pose[13], pose[14] = [0.68, 0.58, 0], [0.32, 0.58, 0]  # elbows
    pose[15], pose[16] = [0.66, 0.72, 0], [0.34, 0.72, 0]  # wrists
    pose[17:23, :2] = np.vstack([pose[15, :2]] * 3 + [pose[16, :2]] * 3) + rng.normal(0, 0.01, (6, 2))
    pose[23], pose[24] = [0.58, 0.85, 0], [0.42, 0.85, 0]  # hips
    pose[25:, :2] = [0.5, 0.95]
    return pose


def gloss_template(rng: np.random.Generator) -> dict:
    """Random but fixed motion parameters for one gloss."""
    return {
        "centre": rng.uniform([0.3, 0.3], [0.7, 0.65], size=(2, 2)),   # start position of each hand
        "amp": rng.uniform(0.02, 0.12, size=(2, 2)),
        "freq": rng.uniform(0.5, 2.5, size=(2, 2)),
        "phase": rng.uniform(0, 2 * np.pi, size=(2, 2)),
        "drift": rng.normal(0, 0.08, size=(2, 2)),
        "shape": rng.normal(0, 0.03, size=(2, config.N_HAND, 2)),         # handshape
        "two_handed": rng.random() < 0.5,
    }


def render(tpl: dict, signer: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    T = int(rng.integers(40, 70) * signer["speed"])
    t = np.linspace(0, 1, T)[:, None]
    kp = np.zeros((T, config.N_KEYPOINTS, 3), np.float32)
    mask = np.ones((T, config.N_KEYPOINTS), bool)
    body = signer["body"]
    for hand, sl in ((0, config.LEFT_HAND_SLICE), (1, config.RIGHT_HAND_SLICE)):
        active = hand == 1 or tpl["two_handed"]
        centre = tpl["centre"][hand] + signer["style"][hand]
        path = (centre + tpl["drift"][hand] * t
                + tpl["amp"][hand] * np.sin(2 * np.pi * tpl["freq"][hand] * t + tpl["phase"][hand]))
        if not active:
            path = np.repeat(body[15 + hand, :2][None], T, axis=0)
        shape = tpl["shape"][hand] + signer["hand_style"]
        kp[:, sl, :2] = path[:, None, :] + shape[None] * signer["scale"]
        kp[:, sl, 2] = rng.normal(0, 0.01, (T, config.N_HAND))
    pose = np.repeat(body[None], T, axis=0)
    pose[:, 15, :2] = kp[:, config.N_POSE, :2]        # wrists follow the hands
    pose[:, 16, :2] = kp[:, config.N_POSE + config.N_HAND, :2]
    kp[:, config.POSE_SLICE] = pose
    # signer framing: camera distance (scale) and position (offset)
    kp[..., :2] = (kp[..., :2] - 0.5) * signer["scale"] + 0.5 + signer["offset"]
    kp += rng.normal(0, 0.012, kp.shape).astype(np.float32)
    # detection drop-outs: hands missing in some frames, as MediaPipe often does
    for sl in (config.LEFT_HAND_SLICE, config.RIGHT_HAND_SLICE):
        drop = rng.random(T) < 0.12
        mask[drop, sl] = False
        kp[drop, sl] = 0.0
    return kp, mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signers", type=int, default=10)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--glosses", type=int, default=len(GLOSSES))
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--similarity", type=float, default=0.015, help="smaller = glosses in a family look more alike")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    config.ensure_dirs()
    out_dir = config.PROCESSED_DIR / "synthetic"
    raw_dir = config.DATA_DIR / "interim" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    glosses = GLOSSES[: args.glosses]
    # glosses come in families of similar motions (like ISL minimal pairs), which makes the task non-trivial
    bases = [gloss_template(rng) for _ in range(max(2, len(glosses) // 3))]
    templates = {}
    for i, g in enumerate(glosses):
        b = bases[i % len(bases)]
        templates[g] = {k: (v + rng.normal(0, args.similarity, np.shape(v)) if k not in ("two_handed",) else v)
                        for k, v in b.items()}
    signers = [{
        "id": f"S{s + 1:02d}", "body": base_skeleton(rng), "scale": rng.uniform(0.8, 1.2),
        "offset": rng.normal(0, 0.05, 2), "speed": rng.uniform(0.8, 1.25),
        "style": rng.normal(0, 0.05, (2, 2)), "hand_style": rng.normal(0, 0.02, (config.N_HAND, 2)),
    } for s in range(args.signers)]

    rows = []
    n = 0
    for s in signers:
        for g in glosses:
            for r in range(args.reps):
                n += 1
                vid = f"SYN{n:05d}"
                kp, mask = render(templates[g], s, rng)
                np.savez_compressed(raw_dir / f"{vid}.npz", kp=kp, mask=mask)
                feats = to_features(kp, mask)
                path = out_dir / f"{vid}.npy"
                np.save(path, feats)
                rows.append({
                    "video_id": vid, "dataset": "SYNTHETIC", "source_url": "", "local_path": None,
                    "landmark_path": config.rel(path), "raw_landmark_path": config.rel(raw_dir / f"{vid}.npz"),
                    "signer_id": s["id"], "group_id": s["id"], "gloss": g, "english_text": g.replace("_", " ").lower(),
                    "category": "", "start_time": 0.0, "end_time": round(len(kp) / 25.0, 2),
                    "duration": round(len(kp) / 25.0, 2), "fps": 25.0, "width": 640, "height": 480,
                    "license": "synthetic (generated)", "confidence": 1.0,
                })
    df = signer_disjoint_split(pd.DataFrame(rows), val_frac=0.2, test_frac=0.2, seed=args.seed)
    path = save_videos(df)
    print(f"Wrote {len(df)} synthetic clips ({len(glosses)} glosses x {args.signers} signers x {args.reps} reps) -> {path}")
    print(df.groupby("split")["signer_id"].unique().to_string())


if __name__ == "__main__":
    main()
