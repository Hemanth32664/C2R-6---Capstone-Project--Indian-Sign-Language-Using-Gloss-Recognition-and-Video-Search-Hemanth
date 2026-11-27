"""Vector index for embeddings. Uses FAISS when installed, otherwise an exact NumPy index with the
same interface, so the search engine works on any machine. Vectors are L2-normalised and compared by
inner product, i.e. cosine similarity."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# FAISS and PyTorch each ship their own OpenMP runtime. On macOS, loading both into one process
# crashes with SIGSEGV (seen on Apple Silicon with faiss-cpu 1.8+ and torch 2.x). The exact NumPy
# index gives identical results and is fast for libraries up to ~100k clips, so on macOS FAISS is
# used only when LANG70_FAISS=1. LANG70_FAISS=0 disables it everywhere.
_FAISS_MODE = os.environ.get("LANG70_FAISS", "auto").strip().lower()
if _FAISS_MODE in ("0", "false", "no", "off") or (_FAISS_MODE == "auto" and sys.platform == "darwin"):
    faiss = None
    HAVE_FAISS = False
else:
    try:
        import faiss  # type: ignore
        HAVE_FAISS = True
    except ImportError:  # pragma: no cover - depends on environment
        faiss = None
        HAVE_FAISS = False


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class VectorIndex:
    def __init__(self, dim: int, use_faiss: bool | None = None):
        self.dim = int(dim)
        self.use_faiss = HAVE_FAISS if use_faiss is None else (use_faiss and HAVE_FAISS)
        self.ids: list[str] = []
        self._index = faiss.IndexFlatIP(self.dim) if self.use_faiss else None
        self._matrix = np.zeros((0, self.dim), dtype=np.float32)

    @property
    def backend(self) -> str:
        return "faiss" if self.use_faiss else "numpy"

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, vectors: np.ndarray, ids: list[str]) -> None:
        vectors = l2_normalize(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {vectors.shape[1]}")
        if len(vectors) != len(ids):
            raise ValueError("vectors and ids must have the same length")
        if self.use_faiss:
            self._index.add(vectors)
        else:
            self._matrix = np.vstack([self._matrix, vectors])
        self.ids.extend(str(i) for i in ids)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = l2_normalize(query)
        k = min(k, len(self.ids))
        if self.use_faiss:
            scores, idx = self._index.search(q, k)
            scores, idx = scores[0], idx[0]
        else:
            sims = self._matrix @ q[0]
            idx = np.argsort(-sims)[:k]
            scores = sims[idx]
        return [(self.ids[i], float(s)) for i, s in zip(idx, scores) if i >= 0]

    def all_scores(self, query: np.ndarray) -> dict[str, float]:
        """Cosine similarity to every stored vector (used by hybrid ranking)."""
        return dict(self.search(query, len(self.ids)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.use_faiss:
            faiss.write_index(self._index, str(path / "index.faiss"))
            matrix = self._index.reconstruct_n(0, self._index.ntotal) if self._index.ntotal else np.zeros((0, self.dim), np.float32)
        else:
            matrix = self._matrix
        np.save(path / "vectors.npy", matrix)  # always saved, so the index also loads where FAISS is off
        (path / "ids.json").write_text(json.dumps({"dim": self.dim, "ids": self.ids, "backend": self.backend}))

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        path = Path(path)
        meta = json.loads((path / "ids.json").read_text())
        if (path / "index.faiss").exists() and HAVE_FAISS:
            obj = cls(meta["dim"], use_faiss=True)
            obj._index = faiss.read_index(str(path / "index.faiss"))
        elif (path / "vectors.npy").exists():
            obj = cls(meta["dim"], use_faiss=False)
            obj._matrix = np.load(path / "vectors.npy")
        else:
            raise FileNotFoundError(f"No index data in {path} (FAISS index needs `pip install faiss-cpu`)")
        obj.ids = meta["ids"]
        return obj
