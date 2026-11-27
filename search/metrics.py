"""Retrieval metrics: Precision@K, Recall@K, Average Precision / mAP, MRR, nDCG@K."""
from __future__ import annotations

import numpy as np


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for r in ranked[:k] if r in relevant) / k if k else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for r in ranked[:k] if r in relevant) / len(relevant) if relevant else 0.0


def average_precision(ranked: list[str], relevant: set[str], k: int | None = None) -> float:
    ranked = ranked[:k] if k else ranked
    hits, total = 0, 0.0
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            hits += 1
            total += hits / i
    denom = min(len(relevant), k) if k else len(relevant)
    return total / denom if denom else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 1) for i, r in enumerate(ranked[:k], start=1) if r in relevant)
    ideal = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_rankings(runs: list[tuple[list[str], set[str]]], k: int = 5) -> dict:
    """runs = [(ranked_ids, relevant_ids), ...] -> averaged metrics."""
    if not runs:
        return {}
    return {
        f"precision@{k}": float(np.mean([precision_at_k(r, rel, k) for r, rel in runs])),
        f"recall@{k}": float(np.mean([recall_at_k(r, rel, k) for r, rel in runs])),
        f"recall@{2 * k}": float(np.mean([recall_at_k(r, rel, 2 * k) for r, rel in runs])),
        f"mAP@{2 * k}": float(np.mean([average_precision(r, rel, 2 * k) for r, rel in runs])),
        "MRR": float(np.mean([reciprocal_rank(r, rel) for r, rel in runs])),
        f"nDCG@{k}": float(np.mean([ndcg_at_k(r, rel, k) for r, rel in runs])),
        "n_queries": len(runs),
    }
