"""Translation metrics: chrF (Popovic 2015, the sacreBLEU definition) and exact match.

Implemented here so evaluation needs no extra package; with sacrebleu installed the numbers agree.
"""
from __future__ import annotations

from collections import Counter


def _grams(text: str, n: int) -> Counter:
    s = "".join(text.split())
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hypotheses: list[str], references: list[str], max_n: int = 6, beta: float = 2.0) -> float:
    """Corpus-level chrF in [0, 100]: character n-gram F-beta averaged over n = 1..max_n."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    precision = recall = 0.0
    used = 0
    for n in range(1, max_n + 1):
        match = hyp_total = ref_total = 0
        for h, r in zip(hypotheses, references):
            hg, rg = _grams(h, n), _grams(r, n)
            match += sum(min(c, rg[g]) for g, c in hg.items())
            hyp_total += sum(hg.values())
            ref_total += sum(rg.values())
        if hyp_total and ref_total:
            precision += match / hyp_total
            recall += match / ref_total
            used += 1
    if not used:
        return 0.0
    precision, recall = precision / used, recall / used
    b2 = beta * beta
    return 100 * (1 + b2) * precision * recall / (b2 * precision + recall) if precision + recall else 0.0


def exact_match(hypotheses: list[str], references: list[str]) -> float:
    norm = lambda s: " ".join(s.lower().replace(",", "").split())  # noqa: E731
    return sum(norm(h) == norm(r) for h, r in zip(hypotheses, references)) / max(1, len(references))
