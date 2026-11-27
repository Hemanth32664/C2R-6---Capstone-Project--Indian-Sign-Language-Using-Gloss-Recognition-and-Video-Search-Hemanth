"""Download INCLUDE (Indian Sign Language, 263 words, CC-BY-4.0) and its official split.

Where things are now (checked October 2026):
  * Videos:  Zenodo record 4010759 — 56.8 GB in per-category zip parts (e.g. Greetings_1of2.zip).
  * Split:   Hugging Face dataset ai4bharat/INCLUDE — data/{train,val,test}-00000-of-00001.parquet with columns
             parent_label, label, video_path ("Colours/50. Yellow/MVI_5194.MOV") and include_50. The old GitHub /
             Google Drive split links are gone; this replaces them.

Examples
    python scripts/download_include.py --splits-only                 # ~120 kB, writes data/raw/include_splits.csv
    python scripts/download_include.py --include-50                  # the categories that hold INCLUDE-50
    python scripts/download_include.py --categories Greetings Animals Colours
    python scripts/download_include.py --all                         # everything (56.8 GB)
    python scripts/download_include.py --list                        # show the parts and their sizes

Then:
    python scripts/prepare_dataset.py --format include --root data/raw/INCLUDE \\
           --splits data/raw/include_splits.csv [--include-50]

Downloads resume: a part that is already complete is skipped; an interrupted one restarts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import config  # noqa: E402

ZENODO_API = "https://zenodo.org/api/records/4010759"
HF_BASE = "https://huggingface.co/datasets/ai4bharat/INCLUDE/resolve/main/data"
HF_FILES = {"train": "train-00000-of-00001.parquet", "val": "val-00000-of-00001.parquet",
            "test": "test-00000-of-00001.parquet"}
RAW = config.DATA_DIR / "raw"
UA = {"User-Agent": "LANG70-dataset-downloader/1.0"}


def fetch(url: str, dest: Path, expected_size: int | None = None, attempts: int = 240) -> None:
    """Download with resume: a dropped connection or timeout continues from the bytes already saved
    (HTTP Range), retrying with back-off, so a slow or flaky link cannot stop a 20 GB download.
    `attempts` counts failures in a row WITHOUT progress (waits are capped at 60 s), so the default rides
    out an internet outage of about 4 hours; any progress resets the count."""
    if dest.exists() and (not expected_size or dest.stat().st_size == expected_size):
        print(f"  already complete: {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    attempt, best = 0, -1
    while attempt < attempts:
        attempt += 1
        have = tmp.stat().st_size if tmp.exists() else 0
        if have > best:  # progress since the last failure: start counting again
            attempt, best = 1, have
        if expected_size and have == expected_size:
            break
        headers = dict(UA, **({"Range": f"bytes={have}-"} if have else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if have and r.status != 206:  # server ignored the range: start this part again
                    have = 0
                total = expected_size or (have + int(r.headers.get("Content-Length") or 0))
                step = max(total // 20, 1 << 20)
                nxt = (have // step + 1) * step
                with open(tmp, "ab" if have else "wb") as f:
                    done = have
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if done >= nxt:
                            print(f"  {dest.name}: {done / 2**30:.2f} / {total / 2**30:.2f} GB" if total
                                  else f"  {done >> 20} MB")
                            nxt += step
            if not expected_size or tmp.stat().st_size >= expected_size:
                break
        except (OSError, TimeoutError, urllib.error.URLError) as exc:  # network hiccup: wait and resume
            wait = min(60, 5 * attempt)
            print(f"  {dest.name}: connection problem ({exc.__class__.__name__}: {exc}); "
                  f"resuming in {wait}s (attempt {attempt}/{attempts})")
            time.sleep(wait)
    else:
        raise SystemExit(f"{dest.name}: still failing after {attempts} attempts. Check the internet and run again.")
    if expected_size and tmp.stat().st_size != expected_size:
        raise SystemExit(f"{dest.name}: got {tmp.stat().st_size} bytes, expected {expected_size}. Run again to retry.")
    tmp.replace(dest)


def zenodo_files(attempts: int = 120) -> list[dict]:
    for attempt in range(1, attempts + 1):  # the internet may be down when this starts: wait for it
        try:
            with urllib.request.urlopen(urllib.request.Request(ZENODO_API, headers=UA), timeout=60) as r:
                rec = json.load(r)
            break
        except (OSError, TimeoutError, urllib.error.URLError, ValueError) as exc:
            print(f"  Zenodo not reachable ({exc.__class__.__name__}: {exc}); retrying in 60s ({attempt}/{attempts})")
            time.sleep(60)
    else:
        raise SystemExit("Zenodo stayed unreachable for 2 hours. Check the internet and run again.")
    files = []
    for f in rec.get("files", []):
        key = f.get("key") or f.get("filename")
        url = (f.get("links") or {}).get("self") or f"https://zenodo.org/records/4010759/files/{key}?download=1"
        files.append({"key": key, "size": int(f.get("size") or 0), "url": url})
    if not files:
        raise SystemExit("Zenodo returned no files for record 4010759. Open https://zenodo.org/records/4010759 to check.")
    return files


def category_of(zip_key: str) -> str:
    """'Days_and_Time_2of3.zip' -> 'Days and Time'."""
    stem = zip_key.rsplit(".", 1)[0]
    stem = stem.rsplit("_", 1)[0] if "of" in stem.rsplit("_", 1)[-1] else stem
    return stem.replace("_", " ")


def download_splits() -> Path:
    import pandas as pd

    out_dir = RAW / "include_splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, name in HF_FILES.items():
        dest = out_dir / name
        print(f"split {split}: {HF_BASE}/{name}")
        fetch(f"{HF_BASE}/{name}", dest)
        try:
            t = pd.read_parquet(dest)
        except ImportError as exc:
            raise SystemExit("Reading Parquet needs pyarrow: pip install pyarrow") from exc
        t["split"] = split
        frames.append(t)
    table = pd.concat(frames, ignore_index=True)
    csv = RAW / "include_splits.csv"
    table.to_csv(csv, index=False)
    print(f"wrote {csv}: " + ", ".join(f"{k} {v}" for k, v in table["split"].value_counts().items()))
    return csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--splits-only", action="store_true", help="only the official train/val/test split")
    g.add_argument("--list", action="store_true", help="list the zip parts on Zenodo")
    g.add_argument("--categories", nargs="+", help="category names, e.g. Greetings Animals 'Days and Time'")
    g.add_argument("--include-50", action="store_true", help="categories needed for the INCLUDE-50 subset")
    g.add_argument("--all", action="store_true", help="every part (56.8 GB)")
    ap.add_argument("--out", default=str(RAW / "INCLUDE"), help="folder to unzip the videos into")
    ap.add_argument("--keep-zips", action="store_true", help="keep the zip files after unzipping")
    args = ap.parse_args()

    if args.splits_only:
        download_splits()
        return

    files = [f for f in zenodo_files() if f["key"].lower().endswith(".zip")]
    cats = sorted({category_of(f["key"]) for f in files})
    if args.list:
        for f in files:
            print(f"{f['key']:40s} {f['size'] / 2**30:6.2f} GB   category: {category_of(f['key'])}")
        print(f"{len(files)} parts, {sum(f['size'] for f in files) / 2**30:.1f} GB; categories: {', '.join(cats)}")
        return

    if args.all:
        wanted = set(cats)
    elif args.include_50:
        import pandas as pd

        csv = RAW / "include_splits.csv"
        if not csv.exists():
            csv = download_splits()
        t = pd.read_csv(csv)
        sub = t[t["include_50"].astype(str).str.lower().isin(["true", "1"])]
        wanted = set(sub["parent_label"].astype(str))
        print(f"INCLUDE-50 uses {sub['label'].nunique()} words in categories: {', '.join(sorted(wanted))}")
    else:
        lookup = {c.lower().replace("_", " "): c for c in cats}
        unknown = [c for c in args.categories if c.lower().replace("_", " ") not in lookup]
        if unknown:
            raise SystemExit(f"Unknown categories {unknown}. Available: {', '.join(cats)}")
        wanted = {lookup[c.lower().replace("_", " ")] for c in args.categories}

    parts = [f for f in files if category_of(f["key"]) in wanted]
    size = sum(f["size"] for f in parts) / 2**30
    print(f"Downloading {len(parts)} parts ({size:.1f} GB) for: {', '.join(sorted(wanted))}")
    zips = Path(args.out).resolve().parent / "include_zips"  # next to the videos, not inside the project
    zips.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_file = zips / "DONE_PARTS.txt"  # parts already downloaded AND unzipped (the zip itself is deleted)
    done_parts = set(done_file.read_text().split()) if done_file.exists() else set()
    for f in parts:
        if f["key"] in done_parts:
            print(f"  already downloaded and unzipped: {f['key']}")
            continue
        dest = zips / f["key"]
        fetch(f["url"], dest, f["size"])
        print(f"  unzipping {dest.name} -> {out}")
        with zipfile.ZipFile(dest) as z:
            for m in z.infolist():  # guard against paths that escape the output folder
                target = (out / m.filename).resolve()
                if not str(target).startswith(str(out.resolve())):
                    raise SystemExit(f"Unsafe path in {dest.name}: {m.filename}")
            z.extractall(out)
        with open(done_file, "a") as fh:
            fh.write(f["key"] + "\n")
        if not args.keep_zips:
            dest.unlink()
    print(f"Done. Next: python scripts/prepare_dataset.py --format include --root {out} "
          f"--splits {RAW / 'include_splits.csv'}{' --include-50' if args.include_50 else ''}")


if __name__ == "__main__":
    main()
