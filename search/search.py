"""Query-based ISL video search.

Search layer 1 (metadata/keyword): exact gloss / dictionary-word matches and word overlap.
Search layer 2 (semantic): query embedding vs gloss-document embeddings ("signs related to education").
Hybrid:  score = a*keyword + b*gloss + c*semantic + d*metadata, weights tuned on validation queries.
Video-to-video: an ISL clip is embedded by the recognition model and matched against the library index.

Every library row in videos.csv is a *segment* (video_id, gloss, start_time, end_time), so results can
open the exact moment a sign occurs instead of the whole video.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ml import config
from search.embeddings import build_gloss_text_index
from search.faiss_index import VectorIndex, l2_normalize
from search.metrics import evaluate_rankings
from translation.gloss_dictionary import GlossDictionary

STOPWORDS = {"sign", "signs", "related", "to", "for", "the", "a", "an", "of", "video", "videos", "show", "me",
             "find", "about", "in", "isl", "how", "do", "you", "say", "is", "word", "words", "please", "with"}
DEFAULT_WEIGHTS = {"keyword": 0.35, "gloss": 0.25, "semantic": 0.30, "metadata": 0.10}
MODE_WEIGHTS = {
    "keyword": {"keyword": 0.6, "gloss": 0.4, "semantic": 0.0, "metadata": 0.0},
    "semantic": {"keyword": 0.0, "gloss": 0.0, "semantic": 1.0, "metadata": 0.0},
}


def tokenize(text: str) -> list[str]:
    """Whitespace/punctuation tokenizer that keeps Indic scripts intact (\\w would split vowel signs),
    plus a light English plural stem (pets -> pet)."""
    out = []
    for t in re.split(r"[\s.,;:!?\"'()\[\]{}/_-]+", text.lower()):
        if not t or t in STOPWORDS:
            continue
        out.append(t)
        if t.isascii() and len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            out.append(t[:-1])
    return out


def segment_id(row) -> str:
    start = row.get("start_time")
    if start is None or (isinstance(start, float) and np.isnan(start)):
        return str(row["video_id"])
    return f"{row['video_id']}@{float(start):.2f}"


class SearchEngine:
    def __init__(self, segments: pd.DataFrame, dictionary: GlossDictionary | None = None,
                 weights: dict | None = None, vocabulary: list[str] | None = None):
        """vocabulary: the glosses that can be found (also ones with no video). Default: glosses in `segments`."""
        self.dictionary = dictionary or GlossDictionary()
        seg = segments.copy()
        seg["gloss"] = seg["gloss"].astype(str).str.upper()
        seg["segment_id"] = [segment_id(r) for r in seg.to_dict("records")]
        self.segments = seg.drop_duplicates("segment_id").set_index("segment_id", drop=False)
        self.segments.index.name = None  # avoid index/column name clash in sort_values
        self.glosses = sorted({g.upper() for g in vocabulary}) if vocabulary else sorted(self.segments["gloss"].unique())
        self._allowed = set(self.glosses)
        self.encoder, _, self.gloss_matrix = build_gloss_text_index(self.dictionary, self.glosses)
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.video_index: VectorIndex | None = None

    # -------------------------------------------------------------- gloss-level scores
    def _gloss_scores(self, query: str) -> pd.DataFrame:
        cache = self.__dict__.setdefault("_score_cache", {})
        if query not in cache:
            if len(cache) > 512:
                cache.clear()
            cache[query] = self._compute_gloss_scores(query)
        return cache[query].copy()

    def _compute_gloss_scores(self, query: str) -> pd.DataFrame:
        q_tokens = set(tokenize(query))
        q_norm = query.strip().lower().replace("_", " ")
        sem = (self.gloss_matrix @ l2_normalize(self.encoder.encode([query]))[0]) if q_norm else np.zeros(len(self.glosses))
        # TF-IDF rows are not unit length by construction -> normalise them here
        norms = np.linalg.norm(self.gloss_matrix, axis=1)
        sem = np.clip(sem / np.maximum(norms, 1e-12), 0, 1)
        if self.encoder.model_name.startswith("tfidf"):
            sem = np.clip(sem / 0.5, 0, 1)  # TF-IDF cosines are small; rescale so 0.5 counts as a strong match
        rows = []
        for g, s in zip(self.glosses, sem):
            e = self.dictionary.get(g)
            names = {g.lower().replace("_", " ")}
            if e:
                names |= {w.lower() for w in e.words.values() if w}
            name_tokens = set(itertools.chain.from_iterable(tokenize(n) for n in names))
            related = set(itertools.chain.from_iterable(tokenize(r) for r in (e.related if e else [])))
            if q_tokens:
                kw = (len(q_tokens & name_tokens) + 0.5 * len(q_tokens & related)) / len(q_tokens)
            else:
                kw = 0.0
            exact = 1.0 if q_norm in names else 0.0
            cat = (e.category.replace("_", " ") if e else "")
            meta = 1.0 if cat and (set(tokenize(cat)) & q_tokens) else 0.0
            rows.append({"gloss": g, "keyword": min(kw, 1.0), "gloss_match": exact, "semantic": float(s), "metadata": meta})
        return pd.DataFrame(rows).set_index("gloss")

    def search_text(self, query: str, top_k: int = 10, mode: str = "hybrid", weights: dict | None = None,
                    min_score: float = 0.03, clips_per_gloss: int = 3, relative_cutoff: float = 0.3) -> list[dict]:
        """Rank signs (glosses) for a text query; each result carries its best matching clips.

        Results are grouped by gloss so one sign with many recordings cannot fill the whole page.
        """
        if mode not in ("hybrid", "keyword", "semantic"):
            raise ValueError("mode must be hybrid, keyword or semantic")
        if not query or not query.strip():
            return []
        w = weights or (self.weights if mode == "hybrid" else MODE_WEIGHTS[mode])
        gs = self._gloss_scores(query)
        gs["score"] = (w["keyword"] * gs["keyword"] + w["gloss"] * gs["gloss_match"]
                       + w["semantic"] * gs["semantic"] + w["metadata"] * gs["metadata"])
        gs = gs[gs["score"] >= min_score].sort_values("score", ascending=False, kind="stable")
        if len(gs) and relative_cutoff > 0:  # drop weak tail matches far below the best one
            gs = gs[gs["score"] >= relative_cutoff * gs["score"].iloc[0]]
        gs = gs.head(top_k)
        results = []
        for gloss, r in gs.iterrows():
            seg = self.segments[self.segments["gloss"] == gloss]
            if "confidence" in seg:
                seg = seg.sort_values("confidence", ascending=False, kind="stable")
            clips = [self._clip(c) for c in seg.head(clips_per_gloss).to_dict("records")]
            entry = self.dictionary.get(gloss)
            results.append({
                "gloss": gloss,
                "english": entry.words["en"] if entry else gloss.lower(),
                "score": round(float(r["score"]), 4),
                "score_breakdown": {"keyword": round(float(r["keyword"]), 4), "gloss": float(r["gloss_match"]),
                                    "semantic": round(float(r["semantic"]), 4), "metadata": float(r["metadata"])},
                "n_videos": int(len(seg)),
                "clips": clips,
                **({k: clips[0][k] for k in ("segment_id", "video_id", "start", "end", "clip_url")} if clips else {}),
            })
        return results

    # -------------------------------------------------------------- video-to-video
    def build_video_index(self, embeddings: np.ndarray, segment_ids: list[str]) -> VectorIndex:
        self.video_index = VectorIndex(embeddings.shape[1])
        self.video_index.add(embeddings, segment_ids)
        return self.video_index

    def load_video_index(self, path: str | Path = config.INDEX_DIR / "video") -> bool:
        try:
            self.video_index = VectorIndex.load(path)
            return True
        except FileNotFoundError:
            return False

    def search_video(self, embedding: np.ndarray, top_k: int = 10, exclude: str | None = None) -> list[dict]:
        if self.video_index is None or len(self.video_index) == 0:
            raise RuntimeError("Video index not built: run scripts/build_index.py")
        restricted = len(self._allowed) < self.segments["gloss"].nunique()
        hits = self.video_index.search(embedding, (top_k * 20 if restricted else top_k) + (1 if exclude else 0))
        out = []
        for sid, score in hits:
            if sid == exclude or sid not in self.segments.index:
                continue
            row = self.segments.loc[sid].to_dict()
            if row["gloss"] not in self._allowed:
                continue
            entry = self.dictionary.get(row["gloss"])
            out.append({**self._clip(row), "gloss": row["gloss"], "english": entry.words["en"] if entry else row["gloss"].lower(),
                        "score": round(float(score), 4), "score_breakdown": {"video_similarity": round(float(score), 4)}})
        return out[:top_k]

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _val(r, key):
        v = r.get(key)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v

    def _clip(self, r) -> dict:
        start, end, dur = self._val(r, "start_time"), self._val(r, "end_time"), self._val(r, "duration")
        return {
            "segment_id": r["segment_id"], "video_id": str(r["video_id"]),
            "start": float(start) if start is not None else 0.0,
            "end": float(end) if end is not None else (float(dur) if dur is not None else None),
            "dataset": self._val(r, "dataset"), "signer_id": self._val(r, "signer_id"),
            "clip_url": f"/api/videos/{r['video_id']}/clip",
            "preview_url": f"/api/videos/{r['video_id']}/preview",
        }

    def gloss_info(self, gloss: str) -> dict:
        gloss = gloss.upper()
        e = self.dictionary.get(gloss)
        n = int((self.segments["gloss"] == gloss).sum())
        return {**(e.to_dict() if e else {"gloss": gloss, "translations": {}}), "videos": n}

    # -------------------------------------------------------------- evaluation & tuning
    def evaluate(self, queries: pd.DataFrame, mode: str = "hybrid", k: int = 5, weights: dict | None = None) -> dict:
        """queries: columns `query`, `relevant_glosses` (';'-separated). Evaluated on the ranked list of signs."""
        runs = []
        for q in queries.to_dict("records"):
            rel_glosses = {g.strip().upper() for g in str(q["relevant_glosses"]).split(";") if g.strip()}
            relevant = rel_glosses & set(self.glosses)
            if not relevant:
                continue  # query has no relevant sign in this library
            ranked = [r["gloss"] for r in self.search_text(q["query"], top_k=len(self.glosses), mode=mode,
                                                            weights=weights, min_score=1e-6, relative_cutoff=0)]
            runs.append((ranked, relevant))
        return evaluate_rankings(runs, k)

    def tune_weights(self, queries: pd.DataFrame, k: int = 5, step: float = 0.2) -> tuple[dict, dict]:
        """Grid search over weight combinations (summing to 1) maximising mAP on validation queries."""
        grid = np.round(np.arange(0, 1 + 1e-9, step), 2)
        best_w, best_m = dict(self.weights), self.evaluate(queries, weights=self.weights, k=k)
        key = f"mAP@{2 * k}"
        for a, b, c in itertools.product(grid, grid, grid):
            d = round(1 - a - b - c, 2)
            if d < 0:
                continue
            w = {"keyword": a, "gloss": b, "semantic": c, "metadata": d}
            m = self.evaluate(queries, weights=w, k=k)
            if m[key] > best_m[key] + 1e-9:
                best_w, best_m = w, m
        self.weights = best_w
        return best_w, best_m
