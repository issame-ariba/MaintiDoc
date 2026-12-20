# Rapport comparatif du reranker (L2.5) — manuels réels

Généré automatiquement le 2026-12-20T14:41:37+00:00 par `python -m src.reranking.evaluate_manuals`.

- Jeu d'adaptation : `data/reranking/manuals/dataset.jsonl` — 1138 exemples vérifiés ({'train': 949, 'val': 89, 'test': 100}), 59 questions rejetées à la vérification.
- Reranker initial : `cross-encoder/ms-marco-MiniLM-L-12-v2` (requête traduite en anglais).
- Reranker adapté : `maintidoc-reranker-v1` (4745 paires, 1 époque(s), 2043.8 s sur CPU).
- Évaluation sur la partie TEST : pages jamais vues à l'entraînement.

## Protocole A — candidats fixes (positif + 4 négatifs difficiles)

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Requêtes | Temps |
|---|---|---|---|---|---|
| none | 0.7756 | 0.7018 | 1.0 | 100 | 0.7 s (total) |
| base | 0.9011 | 0.8682 | 1.0 | 100 | 133.2 s (total) |
| adapted | 0.934 | 0.912 | 1.0 | 100 | 96.6 s (total) |

Écarts appariés (bootstrap, 5 000 tirages, IC 95 %) :

| Comparaison | Δ nDCG@5 [IC 95 %] | Δ MRR@10 [IC 95 %] | Significatif |
|---|---|---|---|
| base vs none | +0.1255 [+0.0763, +0.1734] | +0.1663 [+0.1012, +0.2307] | oui |
| adapted vs none | +0.1584 [+0.1112, +0.2056] | +0.2102 [+0.1473, +0.2728] | oui |
| adapted vs base | +0.0329 [+0.0133, +0.0548] | +0.0438 [+0.0175, +0.0735] | oui |

## Protocole B — pipeline complet PGVector hybride (20 pages candidates) + reranking

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Requêtes | Temps |
|---|---|---|---|---|---|
| none | 0.3783 | 0.3634 | 0.46 | 100 | 1895 ms (médiane) |
| base | 0.4539 | 0.4352 | 0.54 | 100 | 2711 ms (médiane) |
| adapted | 0.4257 | 0.3893 | 0.55 | 100 | 2382 ms (médiane) |

Écarts appariés (bootstrap, 5 000 tirages, IC 95 %) :

| Comparaison | Δ nDCG@5 [IC 95 %] | Δ MRR@10 [IC 95 %] | Significatif |
|---|---|---|---|
| base vs none | +0.0756 [+0.0253, +0.1315] | +0.0718 [+0.0202, +0.1258] | oui |
| adapted vs none | +0.0474 [-0.0021, +0.0992] | +0.0259 [-0.0271, +0.0779] | non |
| adapted vs base | -0.0282 [-0.0517, -0.0069] | -0.0459 [-0.0751, -0.0202] | oui |

## Limites

- Latences mesurées sur CPU partagé avec d'autres tâches : ordre de grandeur seulement.
- Questions générées par des LLM locaux ({'qwen3:14b': 54, 'qwen2.5vl:3b': 346}) à partir des passages et vérifiées automatiquement (termes communs, provenance) : pas d'annotation humaine exhaustive.
- Protocole B : une seule page pertinente par question ; une autre page traitant le même sujet compte comme non pertinente (mesure pessimiste).
- Résultats observés sur ce corpus et ce matériel, pas une garantie de performance.
