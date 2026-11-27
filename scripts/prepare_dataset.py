"""Build data/metadata/videos.csv (the unified metadata layer) from a downloaded dataset folder.

Supported layouts
-----------------
--format include   INCLUDE (Zenodo / AI4Bharat): <root>/<Category>/<NN. Gloss>/<clip>.MOV
                   INCLUDE does not publish signer IDs. Use the official train/val/test split (now hosted on
                   Hugging Face, ai4bharat/INCLUDE; `python scripts/download_include.py --splits-only` saves it
                   as data/raw/include_splits.csv) with --splits, or the script falls back to splitting by
                   video. Neither is signer-independent: state this limitation in the report.
--format isl_data  ISL-DATA: <root>/Videos/UserNNN/...<clip>.mp4 ; signer = UserNNN folder,
                   gloss = parent folder name (or file-name prefix before '_' / '-').
--format folder    Generic: <root>/<GLOSS>/<clip>.mp4, optional signer in file name as 'S01_xxx.mp4'.

Always open the generated CSV and spot-check glosses and signers before training.

    python scripts/prepare_dataset.py --format include --root /data/INCLUDE --include-50-only
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from ml import config  # noqa: E402
from ml.data.dataset import check_no_leakage, save_videos, signer_disjoint_split  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
LICENSES = {"include": "CC-BY-4.0 (INCLUDE, Sridhar et al. 2020)", "isl_data": "see ISL-DATA dataset card",
            "folder": "check source licence"}


def clean_gloss(name: str) -> str:
    """Folder name -> gloss label: '12. Book' -> 'BOOK', 'you (plural)' -> 'YOU_PLURAL', 'Ex. Monsoon' -> 'MONSOON'.
    Words in brackets are kept: they tell different signs apart ('Second' vs 'Second (Number)')."""
    name = re.sub(r"^\s*\d+\s*[.)_-]\s*", "", name)          # "12. Book" -> "Book"
    name = re.sub(r"^\s*ex\.\s*", "", name, flags=re.I)        # "Ex. Monsoon" -> "Monsoon"
    name = name.replace("(", " ").replace(")", " ")
    return re.sub(r"[^\w]+", "_", name.strip()).strip("_").upper()


def match_key(path: str) -> str:
    """'Colours/50. Yellow/MVI_5194.MOV' -> 'YELLOW/mvi_5194.mov'. Gloss folder + file name, so it matches whatever
    the top-level folder is called after unzipping, and identical camera file names in different glosses stay apart."""
    parts = Path(str(path).replace("\\", "/")).parts
    gloss = clean_gloss(parts[-2]) if len(parts) >= 2 else ""
    return f"{gloss}/{parts[-1].lower()}"


def load_split_table(paths: list[str]) -> pd.DataFrame:
    """Read split files (CSV or Parquet). Finds the video path column and the split column; when a file has no split
    column, the split comes from its name (train/val/validation/test), as in the Hugging Face layout."""
    frames = []
    for p in paths:
        t = pd.read_parquet(p) if str(p).lower().endswith(".parquet") else pd.read_csv(p)
        cols = {c.lower(): c for c in t.columns}
        path_col = next((cols[c] for c in ("video_path", "relative_path", "path", "file", "filename", "video")
                         if c in cols), None)
        if path_col is None:
            path_col = next((c for c in t.columns if t[c].astype(str).str.contains(r"\.(mov|mp4|avi|webm|mkv)$",
                                                                                 case=False).mean() > 0.5), None)
        if path_col is None:
            raise SystemExit(f"{p}: no column with video paths found (columns: {list(t.columns)})")
        if "split" in cols:
            split = t[cols["split"]].astype(str)
        else:
            name = Path(p).name.lower()
            guess = next((v for k, v in (("train", "train"), ("validation", "val"), ("val", "val"), ("test", "test"))
                          if k in name), None)
            if guess is None:
                raise SystemExit(f"{p}: no split column and the file name does not say train/val/test")
            split = pd.Series([guess] * len(t))
        out = pd.DataFrame({"_key": t[path_col].map(match_key), "split": split.str.lower().values})
        if "include_50" in cols:
            out["include_50"] = t[cols["include_50"]].values
        frames.append(out)
    s = pd.concat(frames, ignore_index=True)
    s["split"] = s["split"].replace({"validation": "val", "valid": "val", "dev": "val"})
    bad = sorted(set(s["split"]) - {"train", "val", "test"})
    if bad:
        raise SystemExit(f"Unknown split names in the split table: {bad}")
    return s


def scan(root: Path, fmt: str) -> pd.DataFrame:
    rows = []
    skipped_extra = 0
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXT or not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        signer, category = None, ""
        if fmt == "include":
            if len(parts) < 3:
                continue
            if any(x.lower() == "extra" for x in parts[:-1]):
                skipped_extra += 1  # extra takes outside the official benchmark: kept out for comparable results
                continue
            category, gloss = parts[-3], clean_gloss(parts[-2])
        elif fmt == "isl_data":
            users = [x for x in parts if re.fullmatch(r"(?i)user\d+", x)]
            signer = users[0] if users else None
            parent = parts[-2]
            gloss = clean_gloss(parent) if parent != signer else clean_gloss(re.split(r"[_-]", p.stem)[0])
        else:
            gloss = clean_gloss(parts[-2])
            m = re.match(r"(?i)(s\d+|signer\d+|user\d+)[_-]", p.name)
            signer = m.group(1) if m else None
        rows.append({
            "video_id": f"{fmt.upper()}_{len(rows) + 1:06d}", "dataset": fmt.upper(), "source_url": "",
            "local_path": str(p), "landmark_path": None, "signer_id": signer, "group_id": None,
            "gloss": gloss, "english_text": gloss.replace("_", " ").lower(), "category": category,
            "start_time": 0.0, "end_time": None, "duration": None, "fps": None, "width": None, "height": None,
            "split": None, "license": LICENSES[fmt], "relative_path": str(rel),
        })
    if skipped_extra:
        print(f"[prepare] skipped {skipped_extra} videos in 'Extra' folders (not part of the official INCLUDE split)")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["include", "isl_data", "folder"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", "--splits-csv", dest="splits", nargs="+", default=None,
                    help="split table(s): CSV or Parquet with a video path column (e.g. video_path) and a split "
                         "column, or one file per split named *train*/*val*/*test* (Hugging Face layout)")
    ap.add_argument("--include-50", action="store_true",
                    help="keep only the INCLUDE-50 subset (needs a split table with an include_50 column)")
    ap.add_argument("--include-50-list", default=None, help="text file with the INCLUDE-50 glosses, one per line")
    ap.add_argument("--min-clips", type=int, default=2, help="drop glosses with fewer clips")
    ap.add_argument("--out", default=str(config.METADATA_DIR / "videos.csv"))
    args = ap.parse_args()

    df = scan(Path(args.root), args.format)
    if df.empty:
        raise SystemExit(f"No videos found under {args.root} for format {args.format}")
    if args.include_50_list:
        keep = {clean_gloss(x) for x in Path(args.include_50_list).read_text().splitlines() if x.strip()}
        df = df[df["gloss"].isin(keep)]
    counts = df["gloss"].value_counts()
    df = df[df["gloss"].isin(counts[counts >= args.min_clips].index)].reset_index(drop=True)

    if args.splits:
        s = load_split_table(args.splits)
        if args.include_50:
            if "include_50" not in s.columns:
                raise SystemExit("--include-50 needs a split table with an include_50 column (the Hugging Face one has it)")
            s = s[s["include_50"].astype(str).str.lower().isin(["true", "1", "yes"])]
        df["_key"] = df["relative_path"].map(match_key)
        dup = df["_key"].duplicated(keep=False).sum()
        if dup:
            print(f"[prepare] WARNING: {dup} videos share a gloss folder and file name; their split is ambiguous")
        df = df.drop(columns="split").merge(s[["_key", "split"]].drop_duplicates("_key"), on="_key", how="left").drop(columns="_key")
        missing = int(df["split"].isna().sum())
        if missing:
            print(f"[prepare] {missing} videos not in the split table -> dropped")
            df = df.dropna(subset=["split"])
        if df.empty:
            raise SystemExit("No video matched the split table. Check that --root points at the unzipped INCLUDE "
                             "folders (<Category>/<NN. Gloss>/<clip>.MOV).")
        # official lists may have no val split: carve 10% of train out by video
        if not (df["split"] == "val").any():
            tr = df[df["split"] == "train"].sample(frac=0.1, random_state=config.SEED).index
            df.loc[tr, "split"] = "val"
        if df["signer_id"].isna().all():
            print("[prepare] NOTE: INCLUDE has no signer IDs, so the official split is not signer-independent; "
                  "say so in the report.")
    else:
        if df["signer_id"].isna().all():
            print("[prepare] WARNING: no signer IDs available -> splitting by video. This is NOT a signer-independent "
                  "evaluation; say so in the report or use a dataset with signer IDs (e.g. ISL-DATA).")
        df = signer_disjoint_split(df, val_frac=0.15, test_frac=0.15)
        check_no_leakage(df)

    save_videos(df, args.out)
    print(f"[prepare] {len(df)} videos, {df['gloss'].nunique()} glosses, signers: {df['signer_id'].nunique()} -> {args.out}")
    print(df.groupby("split").agg(videos=("video_id", "count"), glosses=("gloss", "nunique")).to_string())


if __name__ == "__main__":
    main()
