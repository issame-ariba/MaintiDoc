# Apport de BGE-M3 / Qdrant dans la recherche hybride

Généré le 2026-12-20T17:29:57+00:00 par `python -m src.evaluation.compare_qdrant`.

- Collection Qdrant : `{'backend': 'Qdrant', 'url': 'http://127.0.0.1:6333', 'collection': 'maintidoc_manuals_bge_m3', 'points': 2292, 'embedding_model': 'bge-m3', 'dimension': 1024}`.
- Fusion : poids RRF BGE-M3 = 2, requête « original » (réglés sur la partie VAL, jamais sur TEST).
- Jeu : partie TEST du jeu d'adaptation (questions FR/EN issues des 3 manuels, une page pertinente).

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Requêtes | Latence médiane | Échecs Qdrant |
|---|---|---|---|---|---|---|
| pgvector / rerank=none | 0.3783 | 0.3634 | 0.46 | 100 | 1918 ms | 0 |
| pgvector+qdrant / rerank=none | 0.4561 | 0.4295 | 0.61 | 100 | 807 ms | 0 |

Écart « avec Qdrant − sans Qdrant » (bootstrap apparié, 5 000 tirages, IC 95 %) :

| Reranking | Δ nDCG@5 [IC 95 %] | Δ MRR@10 [IC 95 %] |
|---|---|---|
| none | +0.0778 [+0.0429, +0.1162] | +0.0661 [+0.0442, +0.0913] |

## Réglage et limites

- Réglage fait sur la partie VAL (89 requêtes) : sans Qdrant nDCG@5 0,416 ; poids 1 (requête anglaise) 0,442 ;
  poids 2 (question d'origine) 0,537 ; poids 3 0,708. Le poids 3 fait sortir les pages Maintenance (p. 21 et 23) de la
  démo Grundfos. Le poids 2 les conserve et a été retenu.
- **Biais favorable à BGE-M3** : les questions du jeu ont été générées à partir de fenêtres de 110 mots découpées comme
  les passages indexés dans Qdrant. Le gain réel sur des questions libres est probablement inférieur. Les trois questions
  de démonstration, rédigées indépendamment, gardent leurs pages attendues (vérifié).
- Latences mesurées sur CPU et GPU partagés avec un autre projet : ordre de grandeur seulement.
