"""Custom words added by users (data/metadata/custom_signs.csv).

A custom word is a new gloss with its English text and optional translations. It joins the active vocabulary
(recognition, translation, search, Teach signs) as soon as it is added; it becomes recognisable after it is
recorded on Teach signs and a model is trained.
"""
from __future__ import annotations

import csv
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from ml import config

FIELDS = ["gloss", "english", "hindi", "telugu", "tamil", "kannada", "pos", "category", "related", "description",
          "created_by", "created_at", "show_demo"]
POS_CHOICES = {"noun": "Word / thing", "verb": "Action", "adj": "Description", "greeting": "Phrase / greeting"}
_lock = threading.Lock()


def path() -> Path:
    return config.METADATA_DIR / "custom_signs.csv"


def to_gloss(text: str) -> str:
    return re.sub(r"[^\w]+", "_", text.strip()).strip("_").upper()


def load() -> list[dict]:
    p = path()
    if not p.exists():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return [{k: (r.get(k) or "") for k in FIELDS} for r in csv.DictReader(f) if (r.get("gloss") or "").strip()]


def _save(rows: list[dict]) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def glosses() -> set[str]:
    return {r["gloss"].upper() for r in load()}


def add(english: str, created_by: str, translations: dict | None = None, pos: str = "noun",
        description: str = "", show_demo: bool = False) -> dict:
    gloss = to_gloss(english)
    if not gloss or len(gloss) > 60:
        raise ValueError("Enter a word or short phrase (up to 60 characters).")
    if pos not in POS_CHOICES:
        raise ValueError(f"Type must be one of: {', '.join(POS_CHOICES)}")
    t = translations or {}
    row = {"gloss": gloss, "english": english.strip().lower(), "hindi": t.get("hi", "").strip(),
           "telugu": t.get("te", "").strip(), "tamil": t.get("ta", "").strip(), "kannada": t.get("kn", "").strip(),
           "pos": pos, "category": "custom", "related": "", "description": description.strip()[:300],
           "created_by": created_by, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "show_demo": "1" if show_demo else "0"}
    with _lock:
        rows = load()
        if any(r["gloss"].upper() == gloss for r in rows):
            raise FileExistsError(f"'{gloss}' already exists.")
        rows.append(row)
        _save(rows)
    return row


def remove(gloss: str) -> dict | None:
    with _lock:
        rows = load()
        keep = [r for r in rows if r["gloss"].upper() != gloss.upper()]
        if len(keep) == len(rows):
            return None
        _save(keep)
        return next(r for r in rows if r["gloss"].upper() == gloss.upper())


def get(gloss: str) -> dict | None:
    return next((r for r in load() if r["gloss"].upper() == gloss.upper()), None)
