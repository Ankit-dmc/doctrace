"""Deterministic retrieval ranking metrics and aggregation helpers."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


def sort_scored_docs(scored_docs: Sequence[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Sort (doc_id, score) deterministically: highest score first, then doc_id ascending."""
    return sorted(scored_docs, key=lambda item: (-float(item[1]), str(item[0])))


def recall_at_k(ranked_ids: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Binary Recall@k over positive qrels (score > 0)."""
    pos = {did for did, s in relevant.items() if s > 0}
    if not pos:
        return 0.0
    hits = len(pos.intersection(ranked_ids[:k]))
    return hits / len(pos)


def dcg_at_k(ranked_ids: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """DCG@k using standard linear gain: rel / log2(rank + 1)."""
    total = 0.0
    for idx, did in enumerate(ranked_ids[:k], start=1):
        gain = float(relevant.get(did, 0))
        if gain > 0:
            total += gain / math.log2(idx + 1)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Normalized DCG@k."""
    ideal_gains = sorted((float(s) for s in relevant.values() if s > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(idx + 1) for idx, g in enumerate(ideal_gains, start=1))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevant, k) / idcg


def mrr_at_k(ranked_ids: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first positive passage within top k."""
    pos = {did for did, s in relevant.items() if s > 0}
    for idx, did in enumerate(ranked_ids[:k], start=1):
        if did in pos:
            return 1.0 / idx
    return 0.0


def score_ranking(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, int],
) -> Dict[str, float]:
    """Compute core DocTrace metrics for a single ranked list."""
    return {
        "recall_at_5": recall_at_k(ranked_ids, relevant, 5),
        "recall_at_30": recall_at_k(ranked_ids, relevant, 30),
        "ndcg_at_5": ndcg_at_k(ranked_ids, relevant, 5),
        "ndcg_at_10": ndcg_at_k(ranked_ids, relevant, 10),
        "mrr_at_10": mrr_at_k(ranked_ids, relevant, 10),
    }


def summarize_scores(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Aggregate per-query metric dicts and warm latencies."""
    if not rows:
        return {}
    keys = ["recall_at_5", "recall_at_30", "ndcg_at_5", "ndcg_at_10", "mrr_at_10"]
    out: Dict[str, float] = {"n_queries": len(rows)}
    for k in keys:
        out[k] = float(np.mean([r[k] for r in rows]))
    if "latency_ms" in rows[0]:
        lats = [float(r["latency_ms"]) for r in rows]
        out["latency_mean_ms"] = float(np.mean(lats))
        out["latency_p50_ms"] = float(np.percentile(lats, 50))
        out["latency_p95_ms"] = float(np.percentile(lats, 95))
    return out
