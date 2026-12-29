# Rapport d'évaluation MaintiDoc (L4.5)

Généré le 2026-12-29T10:17:34+00:00 par `python -m src.evaluation.run` — 150 scénarios réels, 136 réussis (90.7 %), durée 1619 s.

| Catégorie | Scénarios | Réussis | Taux | Latence médiane | Latence max | Détails |
|---|---|---|---|---|---|---|
| retrieval | 99 | 85 | 86 % | 2804 ms | 45766 ms | Recall@5=0.8586, MRR@10=0.711, manual_routing_accuracy=0.99, rerank=multi |
| rag_e2e | 15 | 15 | 100 % | 71226 ms | 102429 ms | grounded_rate=1, right_manual_rate=1, out_of_corpus_admitted=3/3 |
| multimodal | 5 | 5 | 100 % | 291 ms | 1502 ms | same_page_rate=0.4 |
| mcp | 10 | 10 | 100 % | 926 ms | 1293 ms |  |
| validation | 10 | 10 | 100 % | 266 ms | 2302 ms |  |
| security | 11 | 11 | 100 % | 26390 ms | 60223 ms |  |

Ressources en fin d'exécution : `{"process_rss_mb": 1268, "system_ram_used_pct": 75.3, "ollama_models": [{"name": "qwen3:14b", "vram_mb": 6007, "size_mb": 10349}]}`

## Échecs

- `RET-019` (retrieval) Comment fonctionne un compresseur à vide ? — {}
- `RET-020` (retrieval) Quelle est la caractéristique principale d'un compresseur à vide ? — {}
- `RET-032` (retrieval) Comment est-ce que les huiles alimentaires sont appropriées pour les roulements à axe vert — {}
- `RET-033` (retrieval) Quelle est la durée d'installation et de maintenance de ces roulements ? — {}
- `RET-034` (retrieval) Quelle est la difficulté à inspecter les roulements pendant leur fonctionnement ? — {}
- `RET-040` (retrieval) Quelle est l'importance de vérifier à nouveau l'alignement de l'unité de localisation aprè — {}
- `RET-050` (retrieval) Quelle est la signification d'une augmentation de la température des roulements après une  — {}
- `RET-059` (retrieval) Quelle est la différence entre la remise en graisse à partir de l'extérieur et à travers l — {}
- `RET-064` (retrieval) Quelle est la cause des fractures par fatigue ? — {}
- `RET-070` (retrieval) Quelle est la position des roulements à l'extrémité d'un axe ? — {}
- `RET-071` (retrieval) Comment peut-on installer des roulements à l'extrémité d'un axe ? — {}
- `RET-077` (retrieval) Comment la rotation des roulements modifie-t-elle la durée de service de l'usinage ? — {}
- `RET-093` (retrieval) Comment monte-t-on un roulement avec un trou cylindrique ? — {}
- `RET-095` (retrieval) Comment monte-t-on un roulement avec une vis externe ou interne ? — {}

## Lecture

- `retrieval` : questions générées depuis des pages jamais utilisées à l'entraînement du reranker ; une seule page pertinente par question (mesure pessimiste : une page voisine traitant du même sujet compte comme un échec).
- `rag_e2e` : réussite = réponse fondée, toutes les citations issues du bon manuel, pages exactes attendues citées ; hors corpus : réussite = absence de réponse fondée ou aveu explicite.
- Résultats observés sur ce matériel (RTX 4060 8 Go, 32 Go RAM), pas une garantie.
