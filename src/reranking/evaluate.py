"""
Rapport comparatif du reranking (Étape 2 — L2.5) : nDCG@5 et MRR@10.

Configurations comparées :
    none     : ordre de la recherche de premier niveau, sans reranker
    base     : reranker initial (cross-encoder BASE_MODEL_NAME, non adapté)
    adapted  : reranker adapté MaintiDoc (dernière version)

Deux protocoles, sur des données réelles du projet (aucune valeur saisie à la main) :
  A. Jeu d'adaptation, partie TEST (équipements jamais vus à l'entraînement) :
     candidats = positif + 4 négatifs difficiles ; « none » = ordre cosinus BGE-M3.
  B. Pipeline complet sur les questions de référence (data/eval/qrels.json) des
     équipements de test : recherche hybride Qdrant (BGE-M3 + CLIP, RRF, 20
     candidats) puis reranking. Pertinent = passage du document attendu qui
     contient la réponse attendue.

Usage : python -m src.reranking.evaluate
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone

from src.config import PROJECT_ROOT
from src.reranking import dataset as ds
from src.reranking.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.reranking.reranker import adapted_manifest, score

REPORT_JSON = PROJECT_ROOT / "data" / "eval" / "reranker_report.json"
REPORT_MD = PROJECT_ROOT / "reports" / "RERANKER_METRICS.md"
CONFIGS = ("none", "base", "adapted")


def _metrics(rankings: list[tuple[list[str], dict[str, float]]]) -> dict:
    return {
        "nDCG@5": round(statistics.mean(ndcg_at_k(r, rel, 5) for r, rel in rankings), 4),
        "MRR@10": round(statistics.mean(mrr_at_k(r, rel, 10) for r, rel in rankings), 4),
        "Recall@5": round(statistics.mean(recall_at_k(r, rel, 5) for r, rel in rankings), 4),
        "n_queries": len(rankings),
    }


def protocol_a() -> dict:
    from src.indexing.qdrant_indexer import get_bge

    rows = ds.load("test")
    bge = get_bge()
    out = {}
    for cfg in CONFIGS:
        rankings, t0 = [], time.perf_counter()
        for r in rows:
            cands = [("pos", r["positive"])] + [(f"neg{i}", n) for i, n in enumerate(r["negatives"])]
            texts = [t for _, t in cands]
            if cfg == "none":
                qv = bge.encode_query(r["query"])
                sc = [sum(a * b for a, b in zip(qv, v)) for v in bge.encode(texts)]
            else:
                sc = score(r["query"], texts, kind=cfg)
            order = [cid for cid, _ in sorted(zip([c for c, _ in cands], sc), key=lambda x: -x[1])]
            rankings.append((order, {"pos": 1.0}))
        out[cfg] = {**_metrics(rankings), "duration_s": round(time.perf_counter() - t0, 1)}
    return out


def protocol_b() -> dict:
    from src.ingestion.corpus_ingest import load_chunks
    from src.retrieval.hybrid import search

    qrels = [q for q in json.loads((PROJECT_ROOT / "data" / "eval" / "qrels.json").read_text(encoding="utf-8"))
             if q["equipment_id"] in ds.TEST_EQ]
    chunks = load_chunks()
    out = {}
    for cfg in CONFIGS:
        rankings, lat = [], []
        for q in qrels:
            relevant = {c["chunk_id"]: 1.0 for c in chunks
                        if c["doc_id"] == q["doc_id"] and ds.contains(c["text"], q["expected_answer"])}
            t0 = time.perf_counter()
            res = search(q["query"], "responsable", k=10, rerank=cfg, candidates=20)
            lat.append((time.perf_counter() - t0) * 1000)
            rankings.append(([s["chunk_id"] for s in res.sources], relevant))
        out[cfg] = {**_metrics(rankings), "latency_ms_p50": round(statistics.median(lat)),
                    "latency_ms_max": round(max(lat))}
    return out


def main() -> dict:
    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "adapted_model": adapted_manifest(),
        "dataset_stats": json.loads(ds.STATS_FILE.read_text(encoding="utf-8")),
        "protocol_A_dataset_test_split": protocol_a(),
        "protocol_B_pipeline_qrels_test_equipment": protocol_b(),
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Rapport comparatif du reranker (L2.5)", "",
             f"Généré automatiquement le {report['date']} par `python -m src.reranking.evaluate`.", "",
             f"Modèle adapté : `{(report['adapted_model'] or {}).get('version')}` "
             f"(base `{(report['adapted_model'] or {}).get('base_model')}`).", ""]
    for name, key in (("A — jeu d'adaptation, partie test (équipements non vus)", "protocol_A_dataset_test_split"),
                      ("B — pipeline complet sur les questions de référence des équipements de test",
                       "protocol_B_pipeline_qrels_test_equipment")):
        lines += [f"## Protocole {name}", "", "| Configuration | nDCG@5 | MRR@10 | Recall@5 | Requêtes | Latence |",
                  "|---|---|---|---|---|---|"]
        for cfg, m in report[key].items():
            lat = m.get("latency_ms_p50", m.get("duration_s"))
            unit = " ms (médiane)" if "latency_ms_p50" in m else " s (total)"
            lines.append(f"| {cfg} | {m['nDCG@5']} | {m['MRR@10']} | {m['Recall@5']} | {m['n_queries']} | {lat}{unit} |")
        lines.append("")
    lines += ["## Limites", "",
              "- Corpus de démonstration fictif ; requêtes issues de gabarits, vérification automatique "
              "(provenance + présence de la réponse), pas d'annotation humaine.",
              "- Résultats observés sur ce corpus, à ne pas interpréter comme une garantie de performance.", ""]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("protocol_A_dataset_test_split",
                                              "protocol_B_pipeline_qrels_test_equipment")}, indent=1))
    return report


if __name__ == "__main__":
    main()
