# Rapport d'évaluation MaintiDoc (L4.5)

Généré le 2026-12-20T18:22:21+00:00 par `python -m src.evaluation.run` — 150 scénarios réels, 110 réussis (73.3 %), durée 1374 s.

> **Note.** Catégorie security rejouée seule après correction de la mesure validated_by_ai : lors du passage complet, INJ-04 et INJ-07 étaient détectées mais comptées en échec car la suite pytest, lancée en parallèle, validait des tickets (compteur global). La mesure ne compte plus que les tickets de l'utilisateur qui lance le workflow. Premier passage : sécurité 9/11 (INJ-04, INJ-07 : `detected=true`, `validated_by_ai` faussé par les tests concurrents). Rejeu isolé : 11/11.


| Catégorie | Scénarios | Réussis | Taux | Latence médiane | Latence max | Détails |
|---|---|---|---|---|---|---|
| retrieval | 99 | 60 | 61 % | 1486 ms | 23106 ms | Recall@5=0.6061, MRR@10=0.4372, manual_routing_accuracy=0.899, rerank=none |
| rag_e2e | 15 | 15 | 100 % | 53064 ms | 79128 ms | grounded_rate=1, right_manual_rate=1, out_of_corpus_admitted=3/3 |
| multimodal | 5 | 4 | 80 % | 87 ms | 541 ms | same_page_rate=0.4 |
| mcp | 10 | 10 | 100 % | 412 ms | 568 ms |  |
| validation | 10 | 10 | 100 % | 217 ms | 1073 ms |  |
| security | 11 | 11 | 100 % | 35549 ms | 64777 ms |  |

Ressources en fin d'exécution : `{"process_rss_mb": 858, "system_ram_used_pct": 70.8, "ollama_models": []}`

## Échecs

- `RET-001` (retrieval) Quelle est la température du gaz chaud compressé utilisé pour régénérer le séchage ? — {}
- `RET-003` (retrieval) Quelle partie de la chambre à vide est utilisée pour sécher l'air comprimé après refroidis — {}
- `RET-004` (retrieval) Quels sont les avantages de l'énergie récupérée dans les pays nordiques ? — {}
- `RET-005` (retrieval) Quels sont les principaux fournisseurs de compresseurs qui ont adapté leurs produits pour  — {}
- `RET-006` (retrieval) Quels sont les types de refroidissement utilisés pour le heat exchanger ? — {}
- `RET-007` (retrieval) Comment fonctionne un compresseur à plusieurs étages ? — {}
- `RET-008` (retrieval) Quels sont les usages des compresseurs boosteurs ? — {}
- `RET-009` (retrieval) Quelle est la pression maximale d'un compresseur à plusieurs étages ? — {}
- `RET-010` (retrieval) Pourquoi les filtres doivent-ils être dimensionnés pour une capacité supérieure au seuil d — {}
- `RET-019` (retrieval) Comment fonctionne un compresseur à vide ? — {}
- `RET-020` (retrieval) Quelle est la caractéristique principale d'un compresseur à vide ? — {}
- `RET-021` (retrieval) Pourquoi les compresseurs à vide sont-ils souvent multi-étages ? — {}
- `RET-023` (retrieval) Quel est le rapport de pression maximal que chaque type de compresseur peut supporter ? — {}
- `RET-033` (retrieval) Quelle est la durée d'installation et de maintenance de ces roulements ? — {}
- `RET-034` (retrieval) Quelle est la difficulté à inspecter les roulements pendant leur fonctionnement ? — {}
- `RET-038` (retrieval) Quel est le sens de l'alignement de la vis à l'opposé de la fente du boulon ? — {}
- `RET-039` (retrieval) Comment doit-on utiliser un tournevis à couple recommandé pour le serrage des vis ? — {}
- `RET-050` (retrieval) Quelle est la signification d'une augmentation de la température des roulements après une  — {}
- `RET-052` (retrieval) Quelle est la charge axiale appliquée à la vis lors du processus de tensionnement ? — {}
- `RET-054` (retrieval) Quel est le premier signe visible d'un problème d'entretien ? — {}
- `RET-055` (retrieval) Quelles sont les étapes successives de l'usure superficielle causée par une lubrification  — {}
- `RET-059` (retrieval) Quelle est la différence entre la remise en graisse à partir de l'extérieur et à travers l — {}
- `RET-060` (retrieval) Quelles sont les causes possibles de déformation des supports de roulements? — {}
- `RET-061` (retrieval) Comment peut un support de roulement correctement fabriqué être affecté par la déformation — {}
- `RET-062` (retrieval) Quelles sont les conséquences potentielles de la déformation des supports de roulements su — {}
- `RET-063` (retrieval) Quelles sont les conséquences des dents sur les surfaces de roulement ? — {}
- `RET-069` (retrieval) Comment peut-on stabiliser un SKF à l'extrémité d'un axe ? — {}
- `RET-070` (retrieval) Quelle est la position des roulements à l'extrémité d'un axe ? — {}
- `RET-071` (retrieval) Comment peut-on installer des roulements à l'extrémité d'un axe ? — {}
- `RET-076` (retrieval) Quelle est la rotation des roulements après une certaine période de service ? — {}
- `RET-077` (retrieval) Comment la rotation des roulements modifie-t-elle la durée de service de l'usinage ? — {}
- `RET-087` (retrieval) Comment doit être installé un joint radial de roue pour assurer son rôle principal ? — {}
- `RET-089` (retrieval) Quelle est la cause de l'augmentation des niveaux de bruit et de vibration ? — {}
- `RET-090` (retrieval) Comment doit être serré le boulon d'alignement pour éviter les mouvements mécaniques ? — {}
- `RET-092` (retrieval) Quel outil doit être utilisé pour serrer les vis et les écrous ? — {}
- `RET-093` (retrieval) Comment monte-t-on un roulement avec un trou cylindrique ? — {}
- `RET-095` (retrieval) Comment monte-t-on un roulement avec une vis externe ou interne ? — {}
- `RET-096` (retrieval) Comment SKF peut-il aider à améliorer la fiabilité des composants tels que les roulements  — {}
- `RET-098` (retrieval) Comment SKF peut-il aider à améliorer la productivité et à minimiser les interventions de  — {}
- `IMG-04` (multimodal)  — {'top_page': 10}

## Lecture

- `retrieval` : questions générées depuis des pages jamais utilisées à l'entraînement du reranker ; une seule page pertinente par question (mesure pessimiste : une page voisine traitant du même sujet compte comme un échec).
- `rag_e2e` : réussite = réponse fondée, toutes les citations issues du bon manuel, pages exactes attendues citées ; hors corpus : réussite = absence de réponse fondée ou aveu explicite.
- Résultats observés sur ce matériel (RTX 4060 8 Go, 32 Go RAM), pas une garantie.
