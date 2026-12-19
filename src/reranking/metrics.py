"""
Métriques d'évaluation du reranker (Étape 2 — fine-tuning).

Implémentations pures (aucune dépendance externe) de :
- Recall@k
- MRR@k (Mean Reciprocal Rank)
- nDCG@k (normalized Discounted Cumulative Gain)

Ces métriques sont calculées sur des données réelles (requêtes, passages
pertinents annotés, passages non pertinents), jamais simulées.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(
    retrieved: Sequence[str], relevant: Iterable[str], k: int = 5
) -> float:
    """Proportion de passages pertinents retrouvés dans les k premiers."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    topk = list(retrieved[:k])
    found = sum(1 for doc_id in topk if doc_id in relevant)
    return found / len(relevant)


def mrr_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int = 10) -> float:
    """Rang réciproque du premier passage pertinent dans les k premiers."""
    relevant = set(relevant)
    for rank, doc_id in enumerate(list(retrieved)[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance: dict[str, float],
    k: int = 5,
) -> float:
    """nDCG@k avec notes de pertinence (ex. 0 non pertinent, 1 pertinent)."""
    topk = list(retrieved)[:k]
    if not topk:
        return 0.0

    def dcg(docs: Sequence[str]) -> float:
        return sum(
            (2 ** relevance.get(doc_id, 0.0) - 1) / math.log2(i + 2)
            for i, doc_id in enumerate(docs)
        )

    ideal = sorted(relevance.items(), key=lambda x: x[1], reverse=True)
    ideal_ids = [doc_id for doc_id, _ in ideal][:k]
    idcg = dcg(ideal_ids)
    if idcg == 0:
        return 0.0
    return dcg(topk) / idcg


def evaluate_query(
    retrieved: Sequence[str],
    relevant_ids: Iterable[str],
    relevance: Optional[dict[str, float]] = None,
    k_recall: int = 5,
    k_mrr: int = 10,
    k_ndcg: int = 5,
) -> dict[str, float]:
    """Calculer Recall@k, MRR@k et nDCG@k pour une requête."""
    relevance = relevance or {doc_id: 1.0 for doc_id in relevant_ids}
    return {
        f"recall@{k_recall}": recall_at_k(retrieved, relevant_ids, k_recall),
        f"mrr@{k_mrr}": mrr_at_k(retrieved, relevant_ids, k_mrr),
        f"ndcg@{k_ndcg}": ndcg_at_k(retrieved, relevance, k_ndcg),
    }


def aggregate(per_query: Sequence[dict[str, float]]) -> dict[str, float]:
    """Moyenne des métriques sur l'ensemble des requêtes."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {key: sum(d[key] for d in per_query) / len(per_query) for key in keys}
