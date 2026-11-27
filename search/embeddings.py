"""Text embeddings for query-based search.

Default: TF-IDF over word and character n-grams of each gloss's "document" (gloss, translations,
category, related words, description). It runs anywhere and handles partial words and typos.
If `sentence-transformers` is installed and LANG70_TEXT_MODEL is set (e.g.
`sentence-transformers/all-MiniLM-L6-v2`), a neural sentence encoder is used instead, which captures
meaning beyond shared words. Report which encoder was used with your results.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from translation.gloss_dictionary import GlossDictionary


def gloss_document(entry) -> str:
    words = " ".join(w for w in entry.words.values() if w)
    return " ".join([entry.gloss.replace("_", " ").lower(), words, entry.category.replace("_", " "),
                     " ".join(entry.related), entry.description])


class TextEncoder:
    def __init__(self, documents: list[str]):
        self.model_name = os.environ.get("LANG70_TEXT_MODEL", "")
        self._st = None
        if self.model_name:
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.model_name)
            except Exception as exc:  # noqa: BLE001 - fall back but say why
                print(f"[search] sentence-transformers unavailable ({exc}); using TF-IDF")
                self._st = None
        if self._st is None:
            self.model_name = "tfidf-word+char"
            self._word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True).fit(documents)
            self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(documents)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._st is not None:
            return np.asarray(self._st.encode(texts, normalize_embeddings=True), dtype=np.float32)
        m = hstack([self._word.transform(texts), 0.5 * self._char.transform(texts)]).toarray()
        return m.astype(np.float32)


def build_gloss_text_index(dictionary: GlossDictionary, glosses: list[str]):
    """Return (encoder, gloss list, matrix of gloss-document embeddings)."""
    docs = []
    for g in glosses:
        e = dictionary.get(g)
        docs.append(gloss_document(e) if e else g.replace("_", " ").lower())
    enc = TextEncoder(docs)
    return enc, list(glosses), enc.encode(docs)
