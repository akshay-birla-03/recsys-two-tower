"""Top-K ranking metrics.

Each function takes ``ranked``: an iterable of item ids ordered best-first, and
``relevant``: a set/collection of held-out positive item ids. Metrics operate on
the top ``k`` of ``ranked``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def _topk(ranked: Sequence[int], k: int) -> list[int]:
    if k <= 0:
        raise ValueError("k must be positive")
    return list(ranked[:k])


def recall_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Fraction of relevant items that appear in the top-k."""
    rel = set(relevant)
    if not rel:
        return 0.0
    top = _topk(ranked, k)
    hits = sum(1 for i in top if i in rel)
    return hits / len(rel)


def precision_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Fraction of the top-k that are relevant."""
    rel = set(relevant)
    top = _topk(ranked, k)
    hits = sum(1 for i in top if i in rel)
    return hits / k


def dcg_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Discounted cumulative gain with binary relevance."""
    rel = set(relevant)
    top = _topk(ranked, k)
    return sum(1.0 / math.log2(idx + 2) for idx, item in enumerate(top) if item in rel)


def ndcg_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Normalized DCG: DCG divided by the ideal DCG for this relevant set."""
    rel = set(relevant)
    if not rel:
        return 0.0
    dcg = dcg_at_k(ranked, rel, k)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Average precision at k for a single ranked list."""
    rel = set(relevant)
    if not rel:
        return 0.0
    top = _topk(ranked, k)
    hits = 0
    score = 0.0
    for idx, item in enumerate(top):
        if item in rel:
            hits += 1
            score += hits / (idx + 1)
    denom = min(len(rel), k)
    return score / denom if denom > 0 else 0.0


def map_at_k(ranked_lists: Sequence[Sequence[int]], relevant_sets: Sequence[Iterable[int]],
             k: int) -> float:
    """Mean average precision at k over many ranked lists."""
    if len(ranked_lists) != len(relevant_sets):
        raise ValueError("ranked_lists and relevant_sets must be the same length")
    if not ranked_lists:
        return 0.0
    return sum(
        average_precision_at_k(r, rel, k)
        for r, rel in zip(ranked_lists, relevant_sets)
    ) / len(ranked_lists)
