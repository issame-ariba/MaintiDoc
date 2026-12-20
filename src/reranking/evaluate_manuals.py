"""
Rapport comparatif du reranking sur les manuels réels (feuille de route L2.5) : nDCG@5, MRR@10.

Configurations : none (sans reranker), base (cross-encoder initial, BASE_MODEL_NAME), adapted (affiné
sur src/reranking/manuals.py, partie train). Évaluation sur la partie TEST (pages jamais
vues à l'entraînement), deux protocoles sur des données réelles :

  A. Candidats fixes : positif + 4 négatifs difficiles ; « none » = ordre TF-IDF.
  B. Pipeline complet : recherche hybride (CLIP + plein texte PostgreSQL [+ BGE-M3/Qdrant
     si actif], RRF, 20 pages candidates) avec la question d'origine (FR ou EN, traduite par
     le glossaire), puis reranking ; pertinent = page du manuel d'où provient le positif.

Usage : python -m src.reranking.evaluate_manuals [--limit N]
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
from src.reranking.reranker import BASE_MODEL_NAME, adapted_manifest, latest_adapted_dir, score

REPORT_JSON = PROJECT_ROOT / "data" / "eval" / "reranker_manuals_report.json"
REPORT_MD = PROJECT_ROOT / "reports" / "RERANKER_METRICS.md"


def configs() -> tuple[str, ...]:
    return ("none", "base", "adapted") if latest_adapted_dir() else ("none", "base")


def _metrics(rankings) -> dict:
    per = [ndcg_at_k(r, rel, 5) for r, rel in rankings]
    return {"nDCG@5": round(statistics.mean(per), 4), "_per_query_ndcg5": per,
            "_per_query_mrr10": [mrr_at_k(r, rel, 10) for r, rel in rankings],
            "MRR@10": round(statistics.mean(mrr_at_k(r, rel, 10) for r, rel in rankings), 4),
            "Recall@5": round(statistics.mean(recall_at_k(r, rel, 5) for r, rel in rankings), 4),
            "n_queries": len(rankings)}


def protocol_a(rows: list[dict]) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    out = {}
    for cfg in configs():
        rankings, t0 = [], time.perf_counter()
        for r in rows:
            ids = ["pos"] + [f"neg{i}" for i in range(len(r["negatives"]))]
            texts = [r["positive"], *r["negatives"]]
            if cfg == "none":
                vec = TfidfVectorizer(sublinear_tf=True).fit(texts + [r["query_en"]])
                sc = linear_kernel(vec.transform([r["query_en"]]), vec.transform(texts)).ravel().tolist()
            else:
                sc = score(r["query_en"], texts, kind=cfg)
            rankings.append(([i for i, _ in sorted(zip(ids, sc), key=lambda x: -x[1])], {"pos": 1.0}))
        out[cfg] = {**_metrics(rankings), "duration_s": round(time.perf_counter() - t0, 1)}
    return out


def protocol_b(rows: list[dict]) -> dict:
    from src.retrieval.hybrid import search

    out = {}
    for cfg in configs():
        rankings, lat = [], []
        for r in rows:
            t0 = time.perf_counter()
            res = search(r["query"], "responsable", k=10, rerank=cfg, candidates=40)
            lat.append((time.perf_counter() - t0) * 1000)
            ranked = list(dict.fromkeys(f"{s['doc_id']}#p{s['page']}" for s in res.sources))
            rankings.append((ranked, {f"{r['doc_id']}#p{r['page']}": 1.0}))
        out[cfg] = {**_metrics(rankings), "latency_ms_p50": round(statistics.median(lat)),
                    "latency_ms_max": round(max(lat))}
    return out


def paired_bootstrap(a: list[float], b: list[float], n: int = 5000, seed: int = 13) -> dict:
    """Différence moyenne b - a et IC 95 % par bootstrap apparié (mêmes requêtes)."""
    import random

    rnd = random.Random(seed)
    d = [y - x for x, y in zip(a, b)]
    means = sorted(statistics.mean(rnd.choices(d, k=len(d))) for _ in range(n))
    return {"delta": round(statistics.mean(d), 4), "ci95": [round(means[int(.025 * n)], 4), round(means[int(.975 * n)], 4)],
            "significant": means[int(.025 * n)] > 0 or means[int(.975 * n)] < 0}


def comparisons(proto: dict) -> dict:
    out = {}
    for a, b in (("none", "base"), ("none", "adapted"), ("base", "adapted")):
        if a in proto and b in proto:
            out[f"{b} vs {a}"] = {m: paired_bootstrap(proto[a][f"_per_query_{m}"], proto[b][f"_per_query_{m}"])
                                  for m in ("ndcg5", "mrr10")}
    return out


def main(limit: int | None = None) -> dict:
    rows = ds.load("test")[:limit] if limit else ds.load("test")
    report = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "adapted_model": adapted_manifest(),
              "dataset_stats": json.loads(ds.STATS_FILE.read_text(encoding="utf-8")),
              "protocol_A_candidates": protocol_a(rows), "protocol_B_pipeline": protocol_b(rows)}
    report["comparisons"] = {k: comparisons(report[k]) for k in ("protocol_A_candidates", "protocol_B_pipeline")}
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    m = report["adapted_model"] or {}
    st = report["dataset_stats"]
    lines = ["# Rapport comparatif du reranker (L2.5) — manuels réels", "",
             f"Généré automatiquement le {report['date']} par `python -m src.reranking.evaluate_manuals`.", "",
             f"- Jeu d'adaptation : `data/reranking/manuals/dataset.jsonl` — {st['examples']} exemples vérifiés "
             f"({st['splits']}), {st['rejected_unverified']} questions rejetées à la vérification.",
             f"- Reranker initial : `{BASE_MODEL_NAME}` (requête traduite en anglais).",
             f"- Reranker adapté : `{m.get('version', 'aucun')}` ({m.get('train_pairs', '?')} paires, "
             f"{m.get('epochs', '?')} époque(s), {m.get('train_duration_s', '?')} s sur CPU).",
             "- Évaluation sur la partie TEST : pages jamais vues à l'entraînement.", ""]
    for title, key in (("A — candidats fixes (positif + 4 négatifs difficiles)", "protocol_A_candidates"),
                       ("B — pipeline complet PGVector hybride (20 pages candidates) + reranking",
                        "protocol_B_pipeline")):
        lines += [f"## Protocole {title}", "", "| Configuration | nDCG@5 | MRR@10 | Recall@5 | Requêtes | Temps |",
                  "|---|---|---|---|---|---|"]
        for cfg, v in report[key].items():
            t = f"{v['latency_ms_p50']} ms (médiane)" if "latency_ms_p50" in v else f"{v['duration_s']} s (total)"
            lines.append(f"| {cfg} | {v['nDCG@5']} | {v['MRR@10']} | {v['Recall@5']} | {v['n_queries']} | {t} |")
        lines += ["", "Écarts appariés (bootstrap, 5 000 tirages, IC 95 %) :", "",
                  "| Comparaison | Δ nDCG@5 [IC 95 %] | Δ MRR@10 [IC 95 %] | Significatif |", "|---|---|---|---|"]
        for name, c in report["comparisons"][key].items():
            n5, m10 = c["ndcg5"], c["mrr10"]
            sig = "oui" if n5["significant"] and m10["significant"] else ("partiel" if n5["significant"] or m10["significant"] else "non")
            lines.append(f"| {name} | {n5['delta']:+} [{n5['ci95'][0]:+}, {n5['ci95'][1]:+}] | "
                         f"{m10['delta']:+} [{m10['ci95'][0]:+}, {m10['ci95'][1]:+}] | {sig} |")
        lines.append("")
    lines += ["## Limites", "",
              "- Latences mesurées sur CPU partagé avec d'autres tâches : ordre de grandeur seulement.",
              f"- Questions générées par des LLM locaux ({st.get('question_models', {})}) à partir des passages et "
              "vérifiées automatiquement (termes communs, provenance) : pas d'annotation humaine exhaustive.",
              "- Protocole B : une seule page pertinente par question ; une autre page traitant le même sujet compte "
              "comme non pertinente (mesure pessimiste).",
              "- Résultats observés sur ce corpus et ce matériel, pas une garantie de performance.", ""]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["comparisons"], indent=1))
    return report


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None)
