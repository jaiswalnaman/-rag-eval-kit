"""Retrieval metrics. Binary relevance: a doc is relevant if its qrel score > 0.

Every function takes `ranked` (doc ids, best first) and `relevant` (a set of doc ids).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant docs that appear in the top k."""
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """1 / rank of the first relevant doc in the top k, or 0 if none."""
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """Binary nDCG@k: DCG of the ranking divided by the best possible DCG."""
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def percentile(values: Iterable[float], p: float) -> float:
    """Linear-interpolated percentile (same as numpy's default), p in [0, 100]."""
    xs = sorted(values)
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * p / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def evaluate(runs: dict[str, list[str]], qrels: dict[str, set[str]]) -> dict[str, float]:
    """Average every metric over the queries in `qrels`. A query with no run scores 0."""
    names = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]
    totals = {n: 0.0 for n in names}
    for qid, rel in qrels.items():
        ranked = runs.get(qid, [])
        totals["recall@1"] += recall_at_k(ranked, rel, 1)
        totals["recall@5"] += recall_at_k(ranked, rel, 5)
        totals["recall@10"] += recall_at_k(ranked, rel, 10)
        totals["mrr@10"] += mrr_at_k(ranked, rel, 10)
        totals["ndcg@10"] += ndcg_at_k(ranked, rel, 10)
    n = max(len(qrels), 1)
    return {k: v / n for k, v in totals.items()}
