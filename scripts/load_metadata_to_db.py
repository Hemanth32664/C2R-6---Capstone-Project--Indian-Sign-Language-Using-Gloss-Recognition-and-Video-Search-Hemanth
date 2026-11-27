"""Load the unified metadata layer (videos.csv, glosses.csv, model metrics) into the database tables
datasets, signers, videos, video_segments, glosses and model_versions (SQLite or PostgreSQL).

    python scripts/load_metadata_to_db.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backend.database.database import SessionLocal, init_db  # noqa: E402
from backend.database.models import Dataset, Gloss, ModelVersion, Signer, Video, VideoSegment  # noqa: E402
from ml import config  # noqa: E402
from ml.data.dataset import load_videos  # noqa: E402
from search.search import segment_id  # noqa: E402


def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def main() -> None:
    init_db()
    df = load_videos()
    glosses = pd.read_csv(config.METADATA_DIR / "glosses.csv", dtype=str).fillna("")
    with SessionLocal() as db:
        for name in df["dataset"].dropna().unique():
            lic = df.loc[df["dataset"] == name, "license"].dropna()
            db.merge(Dataset(id=str(name), license=str(lic.iloc[0]) if len(lic) else None))
        for (signer, ds) in df[["signer_id", "dataset"]].dropna().drop_duplicates().itertuples(index=False):
            db.merge(Signer(id=str(signer), dataset_id=str(ds)))
        for g in glosses.to_dict("records"):
            db.merge(Gloss(gloss=g["gloss"].upper(), english=g["english"], hindi=g["hindi"], telugu=g["telugu"],
                           tamil=g["tamil"], kannada=g["kannada"], category=g["category"], description=g["description"]))
        for r in df.to_dict("records"):
            vid = str(r["video_id"])
            db.merge(Video(id=vid, dataset_id=clean(r["dataset"]), filename=Path(str(r["local_path"])).name if clean(r["local_path"]) else None,
                           title=str(r["gloss"]), path=clean(r["local_path"]), duration=clean(r["duration"]), fps=clean(r["fps"]),
                           width=clean(r["width"]), height=clean(r["height"]), signer_id=clean(r["signer_id"]),
                           split=clean(r["split"]), license=clean(r["license"])))
            db.merge(VideoSegment(id=segment_id(r), video_id=vid, gloss=str(r["gloss"]).upper(),
                                  start_time=clean(r["start_time"]) or 0.0, end_time=clean(r["end_time"]),
                                  confidence=clean(r.get("confidence")), annotation_source=str(r["dataset"])))
        for m in config.MODELS_DIR.glob("*/metrics.json"):
            cfg = json.loads((m.parent / "config.json").read_text()) if (m.parent / "config.json").exists() else {}
            if "model" not in cfg:  # skip non-sign bundles such as the gloss2text translation model
                continue
            db.merge(ModelVersion(id=m.parent.name, model=cfg["model"], metrics=json.loads(m.read_text()).get("test")))
        db.commit()
    print(f"Loaded {len(df)} videos/segments and {len(glosses)} glosses into the database")


if __name__ == "__main__":
    main()
