"""Per-frame RGB features for Model C (RGB) and Model D (RGB + pose fusion).

A frozen ImageNet ResNet-18 turns each of the NUM_FRAMES sampled frames into a 512-d vector:
data/processed/rgb/<id>.npy with shape [NUM_FRAMES, 512]; the path is stored in videos.csv:rgb_path.
Needs: pip install torch torchvision. A GPU is recommended for large datasets.

    python scripts/extract_rgb_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ml import config  # noqa: E402
from ml.data.dataset import load_videos, save_videos  # noqa: E402
from ml.preprocessing.video import read_frames, uniform_indices  # noqa: E402


def main() -> None:
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    tf = weights.transforms()

    df = load_videos()
    if "rgb_path" not in df.columns:
        df["rgb_path"] = None
    df["rgb_path"] = df["rgb_path"].astype(object)
    out_dir = config.PROCESSED_DIR / "rgb"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = df[df["local_path"].notna() & df["rgb_path"].isna()]
    for n, (i, row) in enumerate(todo.iterrows(), start=1):
        frames = read_frames(row["local_path"], max_side=320)
        if not frames:
            continue
        idx = uniform_indices(len(frames), config.NUM_FRAMES)
        batch = torch.stack([tf(torch.from_numpy(frames[j]).permute(2, 0, 1)) for j in idx]).to(device)
        with torch.no_grad():
            feats = net(batch).cpu().numpy().astype(np.float32)
        path = out_dir / f"{row['video_id']}.npy"
        np.save(path, feats)
        df.at[i, "rgb_path"] = config.rel(path)
        if n % 50 == 0:
            save_videos(df)
            print(f"  {n}/{len(todo)}")
    save_videos(df)
    print(f"RGB features done for {len(todo)} videos")


if __name__ == "__main__":
    main()
