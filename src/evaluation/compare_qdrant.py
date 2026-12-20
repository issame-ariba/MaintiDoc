"""
Apport mesuré de la liste BGE-M3/Qdrant dans la recherche hybride (feuille de route : Qdrant + BGE-M3).

Même jeu que le rapport du reranker (partie TEST de data/reranking/manuals, pages jamais vues à
l'entraînement) : la page d'origine du passage est la seule page pertinente.

Configurations comparées, sans reranking puis avec le reranker retenu :
  pgvector       : CLIP (PGVector) + plein texte PostgreSQL, RRF
  pgvector+qdrant: idem + passages BGE-M3 (Qdrant) comme 3e liste RRF

Usage : python -m src.evaluation.compare_qdrant [--limit N] [--rerank none|base|adapted]
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime, timezone

from src.config import PROJECT_ROOT
from src.reranking import manuals as ds
from src.reranking.metrics import mrr_at_k, ndcg_at_k, recall_at_k

REPORT_JSON = PROJECT_ROOT / "data" / "eval" / "qdrant_bge_report.json"
REPORT_MD = PROJECT_ROOT / "reports" / "QDRANT_BGE_METRICS.md"


def run(rows: list[dict], qdrant: bool, rerank: str) -> dict:
    from src.retrieval import hybrid

    hybrid.HYBRID_QDRANT = "on" if qdrant else "off"
    rankings, lat, failures = [], [], 0
    for r in rows:
        t0 = time.perf_counter()
        res = hybrid.search(r["query"], "responsable", k=10, rerank=rerank, candidates=40)
        lat.append((time.perf_counter() - t0) * 1000)
        failures += int(bool(res.timings_ms.get("qdrant_failed")))
        ranked = list(dict.fromkeys(f"{s['doc_id']}#p{s['page']}" for s in res.sources))
        rankings.append((ranked, {f"{r['doc_id']}#p{r['page']}": 1.0}))
    per_n = [ndcg_at_k(x, rel, 5) for x, rel in rankings]
    per_m = [mrr_at_k(x, rel, 10) for x, rel in rankings]
    return {"nDCG@5": round(statistics.mean(per_n), 4), "_per_query_ndcg5": per_n, "_per_query_mrr10": per_m,
            "MRR@10": round(statistics.mean(mrr_at_k(x, rel, 10) for x, rel in rankings), 4),
            "Recall@5": round(statistics.mean(recall_at_k(x, rel, 5) for x, rel in rankings), 4),
            "n_queries": len(rankings), "latency_ms_p50": round(statistics.median(lat)),
            "qdrant_failures": failures}


def main(limit: int | None = None, rerank_modes: tuple[str, ...] = ("none",)) -> dict:
    from src.vectorstore import qdrant_bge

    if not qdrant_bge.available():
        raise SystemExit("Collection Qdrant BGE-M3 absente : lancez d'abord `python -m src.vectorstore.qdrant_bge index`.")
    rows = ds.load("test")[:limit] if limit else ds.load("test")
    results = {}
    for rr in rerank_modes:
        for q in (False, True):
            name = f"{'pgvector+qdrant' if q else 'pgvector'} / rerank={rr}"
            results[name] = run(rows, q, rr)
            print(name, {k: v for k, v in results[name].items() if not k.startswith("_")}, flush=True)
    from src.reranking.evaluate_manuals import paired_bootstrap
    from src.retrieval import hybrid

    deltas = {}
    for rr in rerank_modes:
        a, b = results[f"pgvector / rerank={rr}"], results[f"pgvector+qdrant / rerank={rr}"]
        deltas[rr] = {m: paired_bootstrap(a[f"_per_query_{m}"], b[f"_per_query_{m}"]) for m in ("ndcg5", "mrr10")}
    report = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "qdrant": qdrant_bge.stats(),
              "fusion": {"qdrant_weight": hybrid.QDRANT_WEIGHT, "qdrant_query": hybrid.QDRANT_QUERY},
              "results": results, "qdrant_vs_pgvector": deltas}
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Apport de BGE-M3 / Qdrant dans la recherche hybride", "",
             f"Généré le {report['date']} par `python -m src.evaluation.compare_qdrant`.", "",
             f"- Collection Qdrant : `{report['qdrant']}`.",
             f"- Fusion : poids RRF BGE-M3 = {report['fusion']['qdrant_weight']}, requête "
             f"« {report['fusion']['qdrant_query']} » (réglés sur la partie VAL, jamais sur TEST).",
             "- Jeu : partie TEST du jeu d'adaptation (questions FR/EN issues des 3 manuels, une page pertinente).", "",
             "| Configuration | nDCG@5 | MRR@10 | Recall@5 | Requêtes | Latence médiane | Échecs Qdrant |",
             "|---|---|---|---|---|---|---|"]
    for name, v in results.items():
        lines.append(f"| {name} | {v['nDCG@5']} | {v['MRR@10']} | {v['Recall@5']} | {v['n_queries']} | "
                     f"{v['latency_ms_p50']} ms | {v['qdrant_failures']} |")
    lines += ["", "Écart « avec Qdrant − sans Qdrant » (bootstrap apparié, 5 000 tirages, IC 95 %) :", "",
              "| Reranking | Δ nDCG@5 [IC 95 %] | Δ MRR@10 [IC 95 %] |", "|---|---|---|"]
    for rr, d in deltas.items():
        n5, m10 = d["ndcg5"], d["mrr10"]
        lines.append(f"| {rr} | {n5['delta']:+} [{n5['ci95'][0]:+}, {n5['ci95'][1]:+}] | "
                     f"{m10['delta']:+} [{m10['ci95'][0]:+}, {m10['ci95'][1]:+}] |")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    modes = tuple(sys.argv[sys.argv.index("--rerank") + 1].split(",")) if "--rerank" in sys.argv else ("none",)
    main(lim, modes)
