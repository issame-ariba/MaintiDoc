"""
Évaluation comparative du reranker (Étape 2 — fine-tuning).

Compare trois configurations sur le jeu de test :
  1. sans reranker (ordre initial de la recherche) ;
  2. reranker initial (CrossEncoder de base, non adapté) ;
  3. reranker adapté (fine-tuné sur le dataset MaintiDoc).

Métriques : Recall@5, MRR@10, nDCG@5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from src.reranking.legacy.dataset import (
    RerankExample,
    build_dataset,
    load_dataset,
    load_splits,
    split_dataset,
)
from src.reranking.legacy.metrics import aggregate, evaluate_query
from src.reranking.legacy.reranker import BASE_MODEL_NAME, Reranker


def _initial_order(ex: RerankExample) -> list[str]:
    """Ordre initial : positif d'abord, puis négatifs (simule la recherche brute)."""
    return [ex.positive] + ex.negatives


def _ranked_texts(
    reranker: Reranker, query: str, passages: Iterable[tuple[str, dict]]
) -> list[str]:
    ranked = reranker.rank(query, passages, top_k=None)
    return [p.text for p in ranked]


def evaluate_reranker(
    examples: Iterable[RerankExample],
    model_name: str | Path | None = None,
    device: str = "cpu",
) -> dict:
    """Évaluer un reranker sur des exemples : métriques agrégées."""
    examples = list(examples)
    reranker = None
    if model_name is not None:
        reranker = Reranker(model_name=str(model_name), device=device)

    per_query = []
    for ex in examples:
        query = ex.query
        relevant_ids = {"positive"}
        # pertinence : positive=1, negatives=0
        relevance = {"positive": 1.0}
        for i, neg in enumerate(ex.negatives):
            relevance[f"neg_{i}"] = 0.0

        # 1. sans reranker : ordre initial
        initial = _initial_order(ex)
        initial_metrics = evaluate_query(initial, ["positive"], relevance)

        if reranker is not None:
            passages = [(t, {"kind": ("positive" if t == ex.positive else f"neg_{i}")})
                        for i, t in enumerate([ex.positive] + ex.negatives)]
            ranked_texts = _ranked_texts(reranker, query, passages)
            ranked_labels = [
                "positive" if t == ex.positive else f"neg_{i}"
                for i, t in enumerate([ex.positive] + ex.negatives)
            ]
            # reconstruire l'ordre reranké avec les labels
            label_by_text = {
                t: lab for t, lab in zip(
                    [ex.positive] + ex.negatives,
                    ["positive"] + [f"neg_{i}" for i in range(len(ex.negatives))]
                )
            }
            ranked_relevant = [label_by_text[t] for t in ranked_texts]
            ranked_relevance = {
                label_by_text[t]: relevance[label_by_text[t]] for t in ranked_texts
            }
            ranked_metrics = evaluate_query(
                ranked_relevant, ["positive"], ranked_relevance
            )
        else:
            ranked_metrics = {
                "recall@5": initial_metrics["recall@5"],
                "mrr@10": initial_metrics["mrr@10"],
                "ndcg@5": initial_metrics["ndcg@5"],
            }

        per_query.append(
            {
                "query": query,
                "without_reranker": initial_metrics,
                "with_reranker": ranked_metrics,
            }
        )

    return {
        "n_queries": len(examples),
        "without_reranker": aggregate(
            [pq["without_reranker"] for pq in per_query]
        ),
        "with_reranker": aggregate([pq["with_reranker"] for pq in per_query]),
        "per_query": per_query,
    }


def compare_configs(
    min_examples: int = 800,
    max_examples: int = 1500,
    device: str = "cpu",
) -> dict:
    """Comparer les trois configs et retourner le rapport complet."""
    from src.reranking.legacy.dataset import build_dataset, save_dataset

    dataset_path = Path("data/reranking/dataset.json")
    if not dataset_path.is_file():
        examples = build_dataset(min_examples=min_examples, max_examples=max_examples)
        save_dataset(examples)
    else:
        examples = load_dataset()
        if len(examples) < min_examples:
            examples = build_dataset(min_examples=min_examples, max_examples=max_examples)
            save_dataset(examples)

    splits = split_dataset(examples)
    test_examples = splits["test"]

    # Config 1 : sans reranker (modèle None)
    without = evaluate_reranker(test_examples, model_name=None, device=device)

    # Config 2 : reranker initial (base non adapté)
    base = evaluate_reranker(
        test_examples, model_name=BASE_MODEL_NAME, device=device
    )

    # Config 3 : reranker adapté (si existe)
    adapted_dir = Path("data/reranking/models/adapted")
    if adapted_dir.is_dir():
        adapted = evaluate_reranker(
            test_examples, model_name=str(adapted_dir), device=device
        )
    else:
        adapted = None

    report = {
        "n_test_queries": len(test_examples),
        "device": device,
        "without_reranker": without["without_reranker"],
        "reranker_initial": base["with_reranker"],
        "reranker_adapted": adapted["with_reranker"] if adapted else None,
        "improvement_adapted_vs_initial": None,
    }
    if adapted:
        init = base["with_reranker"]
        adj = adapted["with_reranker"]
        report["improvement_adapted_vs_initial"] = {
            key: round(adj.get(key, 0) - init.get(key, 0), 4)
            for key in init
        }

    # Sauvegarde du rapport
    report_path = Path("data/reranking/evaluation_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
