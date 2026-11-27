"""Unified metadata, signer-disjoint splitting, leakage checks and feature loading."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml import config

VIDEO_COLUMNS = [
    "video_id", "dataset", "source_url", "local_path", "landmark_path", "signer_id", "group_id",
    "gloss", "english_text", "category", "start_time", "end_time", "duration", "fps", "width", "height",
    "split", "license",
]


class LeakageError(RuntimeError):
    """Raised when the same signer/recording appears in more than one split (negative test NT-1)."""


def load_videos(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or config.METADATA_DIR / "videos.csv")
    df = pd.read_csv(path, dtype={"video_id": str, "signer_id": str, "group_id": str})
    for col in VIDEO_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df


def save_videos(df: pd.DataFrame, path: str | Path | None = None) -> Path:
    path = Path(path or config.METADATA_DIR / "videos.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = VIDEO_COLUMNS + [c for c in df.columns if c not in VIDEO_COLUMNS]
    df[cols].to_csv(path, index=False)
    return path


def _group_key(df: pd.DataFrame) -> pd.Series:
    """The unit that must never cross splits: signer, else recording group, else the video itself."""
    key = df["signer_id"].where(df["signer_id"].notna() & (df["signer_id"].astype(str) != ""), None)
    key = key.fillna(df["group_id"]) if "group_id" in df else key
    return key.fillna("video:" + df["video_id"].astype(str)).astype(str)


def signer_disjoint_split(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = config.SEED
) -> pd.DataFrame:
    """Assign train/val/test so that no signer (group) appears in two splits.

    Signers are shuffled and assigned greedily until each split reaches its target share of videos.
    """
    df = df.copy()
    df["_group"] = _group_key(df)
    groups = df.groupby("_group").size().sample(frac=1.0, random_state=seed)
    n = len(df)
    targets = {"test": test_frac * n, "val": val_frac * n}
    counts = {"test": 0, "val": 0}
    assign: dict[str, str] = {}
    for g, size in groups.items():
        for split in ("test", "val"):
            if counts[split] < targets[split]:
                assign[g] = split
                counts[split] += size
                break
        else:
            assign[g] = "train"
    df["split"] = df["_group"].map(assign)
    if (df["split"] == "train").sum() == 0:
        raise ValueError("Not enough signers/groups for a signer-disjoint split.")
    return df.drop(columns="_group")


def check_no_leakage(df: pd.DataFrame) -> None:
    """Fail loudly if any signer/group or source file is shared between splits."""
    df = df.copy()
    df["_group"] = _group_key(df)
    problems = []
    per_group = df.groupby("_group")["split"].nunique()
    leaked = per_group[per_group > 1].index.tolist()
    if leaked:
        problems.append(f"{len(leaked)} signer/group id(s) appear in more than one split, e.g. {leaked[:5]}")
    if df["local_path"].notna().any():
        per_file = df.dropna(subset=["local_path"]).groupby("local_path")["split"].nunique()
        dup = per_file[per_file > 1].index.tolist()
        if dup:
            problems.append(f"{len(dup)} source file(s) appear in more than one split, e.g. {dup[:3]}")
    if problems:
        raise LeakageError("Data leakage detected: " + "; ".join(problems))


class LabelMap:
    """Stable gloss <-> integer mapping, saved next to the model."""

    def __init__(self, glosses: list[str]):
        self.glosses = sorted(set(glosses))
        self.index = {g: i for i, g in enumerate(self.glosses)}

    def encode(self, glosses) -> np.ndarray:
        return np.array([self.index[g] for g in glosses], dtype=np.int64)

    def decode(self, idx: int) -> str:
        return self.glosses[int(idx)]

    def __len__(self) -> int:
        return len(self.glosses)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.glosses, ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "LabelMap":
        return cls(json.loads(Path(path).read_text()))


def load_features(df: pd.DataFrame, root: Path | None = None) -> np.ndarray:
    """Load cached [NUM_FRAMES, 225] feature arrays listed in df['landmark_path']."""
    root = root or config.ROOT
    arrays = []
    for p in df["landmark_path"]:
        path = Path(p)
        if not path.is_absolute():
            path = root / path
        arr = np.load(path)
        if arr.shape != (config.NUM_FRAMES, config.FEATURE_DIM):
            raise ValueError(f"{path} has shape {arr.shape}; re-run scripts/extract_landmarks.py")
        arrays.append(arr.astype(np.float32))
    return np.stack(arrays) if arrays else np.zeros((0, config.NUM_FRAMES, config.FEATURE_DIM), np.float32)


def restrict_to_train_glosses(df: pd.DataFrame) -> pd.DataFrame:
    """Drop val/test rows whose gloss never occurs in train (the model cannot predict unseen classes)."""
    train_glosses = set(df.loc[df["split"] == "train", "gloss"])
    keep = (df["split"] == "train") | df["gloss"].isin(train_glosses)
    dropped = (~keep).sum()
    if dropped:
        print(f"[dataset] dropping {dropped} val/test clips whose gloss is absent from train")
    return df[keep].reset_index(drop=True)
