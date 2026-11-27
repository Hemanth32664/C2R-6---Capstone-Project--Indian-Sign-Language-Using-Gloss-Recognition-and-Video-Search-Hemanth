"""Extract MediaPipe landmarks for every video in videos.csv and cache model-ready features.

For each video:  data/interim/landmarks/<id>.npz  (raw keypoints + mask)
                 data/processed/<dataset>/<id>.npy  ([NUM_FRAMES, 225] features)
Also writes duration/fps/size and a hand-detection quality score back into videos.csv, and a log of
failures to data/metadata/extraction_log.csv. Re-running skips videos that are already done.

    python scripts/extract_landmarks.py            # all videos
    python scripts/extract_landmarks.py --limit 50 # quick test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml import config  # noqa: E402
from ml.data.dataset import load_videos, save_videos  # noqa: E402
from ml.preprocessing.landmarks import LandmarkExtractor, hand_detection_rate  # noqa: E402
from ml.preprocessing.normalization import to_features  # noqa: E402
from ml.preprocessing.video import VideoValidationError, probe_video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "legacy", "tasks"])
    ap.add_argument("--max-frames", type=int, default=64)
    args = ap.parse_args()

    df = load_videos()
    for col in ("landmark_path", "hand_rate"):
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype(object)
    todo = df[df["local_path"].notna() & df["landmark_path"].isna()]
    if args.limit:
        todo = todo.head(args.limit)
    if todo.empty:
        print("Nothing to extract (all videos already have landmark_path).")
        return
    extractor = LandmarkExtractor(args.backend)
    print(f"Extracting {len(todo)} videos with MediaPipe backend '{extractor.backend}'")
    raw_dir = config.DATA_DIR / "interim" / "landmarks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for n, (i, row) in enumerate(todo.iterrows(), start=1):
        vid = row["video_id"]
        try:
            info = probe_video(row["local_path"])
            kp, mask = extractor.extract_video(row["local_path"], max_frames=args.max_frames, fps=info.fps)
            np.savez_compressed(raw_dir / f"{vid}.npz", kp=kp, mask=mask)
            out_dir = config.PROCESSED_DIR / str(row["dataset"]).lower()
            out_dir.mkdir(parents=True, exist_ok=True)
            feat_path = out_dir / f"{vid}.npy"
            np.save(feat_path, to_features(kp, mask))
            rate = hand_detection_rate(mask)
            updates = {"landmark_path": config.rel(feat_path), "duration": round(info.duration, 3), "fps": info.fps,
                       "width": info.width, "height": info.height, "end_time": round(info.duration, 3),
                       "hand_rate": round(rate, 3)}
            for col, value in updates.items():
                df.at[i, col] = value
            log.append({"video_id": vid, "status": "ok", "hand_rate": rate, "error": ""})
        except (VideoValidationError, ValueError, OSError, RuntimeError) as exc:
            log.append({"video_id": vid, "status": "failed", "hand_rate": None, "error": str(exc)})
        if n % 25 == 0 or n == len(todo):
            save_videos(df)  # checkpoint so a crash does not lose work
            rate = n / (time.time() - t0)
            print(f"  {n}/{len(todo)}  ({rate:.2f} videos/s)")
    extractor.close()
    save_videos(df)
    log_df = pd.DataFrame(log)
    log_path = config.METADATA_DIR / "extraction_log.csv"
    log_df.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    bad = log_df[log_df["status"] == "failed"]
    low = log_df[(log_df["status"] == "ok") & (log_df["hand_rate"] < 0.3)]
    print(f"Done: {len(log_df) - len(bad)} ok, {len(bad)} failed, {len(low)} with hands visible in <30% of frames "
          f"(review these). Log: {log_path}")


if __name__ == "__main__":
    main()
