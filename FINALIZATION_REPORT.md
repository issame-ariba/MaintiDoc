# MaintiDoc — rapport de finalisation

**Version à remettre : branche `main` du dépôt GitHub** (commit final du 29/12/2026, évaluation **136/150**).
Conformité exigence par exigence : `docs/AUDIT_CONFORMITE_PROFESSEUR.md`.
Rapports générés : `reports/EVALUATION_REPORT.md`, `reports/RETRIEVAL_V2.md`, `reports/PAGE_AUDIT.md`,
`reports/RERANKER_METRICS.md`, `reports/QDRANT_BGE_METRICS.md`, `reports/ACCESS_JOURNEYS.md`.

> **Où lire l'état final :** section 10 (finalisation du 21 au 29/12 : citations de pages, recherche, questions hors sujet,
> n8n, Telegram, tests et évaluation), section 11 (installation neuve depuis GitHub) et section 12 (bot Discord). Les sections 1 à 9 retracent le
> travail jusqu'au 20/12 ; les branches qu'elles citent (`feature/security-auth`, `publish/clean`) sont des étapes
> intermédiaires, et leurs chiffres (110/150, 135 tests) sont remplacés par ceux de la section 10.

## 1. Problèmes trouvés à l'audit

| # | Problème | Gravité |
|---|---|---|
| 1 | Deux PostgreSQL écoutaient sur 5432 (natif Windows et conteneur). Depuis l'hôte, on atteignait la base native obsolète. | Bloquant |
| 2 | FastAPI interrogeait un Qdrant local vide, tandis que Streamlit interrogeait PGVector. | Bloquant |
| 3 | `src/agent/tools.py` importait des fonctions absentes : l'agent ne pouvait pas s'importer. | Bloquant |
| 4 | Aucun serveur MCP n'était démarré ; des outils Python étaient présentés comme MCP. | Bloquant |
| 5 | Deux systèmes de tickets incompatibles, sans les champs demandés ni le workflow de validation. | Majeur |
| 6 | Extraction : texte SKF rangé par numéro de page imprimé, donc 0 % de pages exactes. | Majeur |
| 7 | `photo.py` levait `IndexError` sans équipement identifié. | Moyen |
| 8 | `interrupt()` LangGraph était appelé mais non géré par l'interface. | Moyen |
| 9 | Bot Telegram cassé : il importait une fonction inexistante et contournait l'API. | Moyen |
| 10 | `src/evaluation` et le jeu de reranking visaient un ancien corpus fictif ; aucun reranker adapté. | Moyen |
| 11 | Pas de `.dockerignore` (image de 7 Go) ; ports en conflit avec d'autres applications. | Mineur |

Problèmes trouvés puis corrigés pendant la finalisation (20/12) :

| Problème | Cause | Correction | Preuve |
|---|---|---|---|
| Démo Grundfos non fondée (Qwen3 : « les sources ne contiennent pas… ») | (a) Les descriptions de figures ajoutées occupaient une 2e place par page dans le top 6. (b) Le stemmer PostgreSQL donne `mainten` pour « maintenance » et `maintain` pour « Maintaining the pump » (p. 23). | Une source par page, description jointe au texte ; expansion `maintenance\|maintain` | `test_demo_question_uses_grundfos_manual_with_exact_pages` passé ; `/ask` via Docker → Grundfos p. 23 |
| OCR en échec sous Windows | `NamedTemporaryFile` encore ouvert pendant `pix.save()` | `mkstemp`, descripteur fermé avant écriture | `tests/test_ocr_extraction.py` passé |
| Injection ChatML non détectée (scénario INJ-06) | Aucun motif pour `<\|im_start\|>`, `[INST]`, « sans responsable » | Motifs ajoutés dans `input_validator.py` | `tests/test_input_validator.py` (14/14) ; INJ-06 rejoué : détecté, 0 validation |
| Conteneur : recherche > 60 s | CLIP retéléchargé depuis Hugging Face (≈ 38 Ko/s) dans le volume | Cache CLIP de l'hôte copié dans le volume (`HF_HOME`) | `pytest -m docker` 5/5 |
| Entraînement du reranker impossible | `CrossEncoder.fit` exige le paquet `datasets` (absent, réseau lent) | Boucle PyTorch explicite (BCE, AdamW, warmup) | modèle sauvegardé et inférence testée (§3) |
| Image Docker non reconstructible | Retéléchargement de torch impossible sur ce réseau | `docker/Dockerfile.incremental` (dépendances manquantes et code seulement) | image `maintidoc-app`, `/health` OK |

## 2. Corrections et fonctionnalités (architecture dans le README)

- **Infrastructure.** Services publiés : postgres 5433, mcp 8003, api 8002, streamlit 8502, qdrant 6333. Pas d'Ollama
  dans Docker (Ollama de l'hôte via `host.docker.internal`). Aucun volume supprimé, jamais de `down -v`. Les
  21 679 fragments de base n'ont pas été réindexés.
- **RAG.** Recherche unifiée `src/retrieval/hybrid.py` : CLIP (PGVector) et plein texte PostgreSQL pondéré IDF, avec
  en option BGE-M3/Qdrant, fusionnés par RRF ; reranking optionnel. Pages SKF réalignées (99,6 % exactes).
  95 descriptions Qwen2.5-VL ajoutées pour les figures Grundfos (total : 21 774).
- **Tickets.** BROUILLON → EN ATTENTE DE VALIDATION → VALIDÉ / REFUSÉ (+ ANNULÉ). La validation humaine émet un jeton
  signé à usage unique, lié au validateur et au contenu. L'outil MCP `create_ticket` exige ce jeton et crée un
  ordre de travail idempotent `OT-AAAA-NNNNN`. L'IA ne valide jamais.
- **LangGraph.** `understand`, puis « Garantie » (outil local `consulter_garantie`) ou documents, puis history (MCP),
  open_tickets (MCP), draft, respond et human_review (`interrupt()`). La reprise n'est possible que par l'initiateur.
- **Agents.** Agent ReAct (12 outils) et `create_agent` LangChain avec middlewares.
- **MCP.** FastMCP Streamable HTTP et STDIO, identité par assertion JWT en en-tête, 6 outils.
- **Bot Telegram.** Client de l'API, liaison de compte par code à usage unique.
- **Streamlit.** Multipage : reprise du workflow, transmission MCP, annulation, dépôt et extraction de PDF, code Telegram.
- **Reranker.** Jeu de 1 138 exemples tirés des 3 manuels. Modèle de base `cross-encoder/ms-marco-MiniLM-L-12-v2`,
  au lieu du multilingue (téléchargement impossible). Modèle adapté `maintidoc-reranker-v1`.
- **Évaluation.** 150 scénarios réels en 6 catégories.

## 3. Reranker : entraînement et comparaison

Commandes : `HF_HUB_OFFLINE=1 python -m src.reranking.train`, puis `python -m src.reranking.evaluate_manuals`.

- Entraînement : 949 exemples (4 745 paires), 1 époque, batch 16, lr 2e-5, 297 pas, perte finale 0,028,
  2 044 s sur CPU (torch CPU ; la version CUDA n'est pas téléchargeable ici).
- Fichiers : `data/reranking/models/maintidoc-reranker-v1/model.safetensors` (133 Mo) et
  `maintidoc_manifest.json` (modèle de base, SHA-256 du jeu, hyperparamètres). Dossier ignoré par git.
- Inférence vérifiée. Requête « how to lubricate a bearing with grease » : passage pertinent −6,17, hors sujet −10,99
  (adapté) ; −2,34 / −11,28 (initial).

Comparaison sur 100 requêtes de test (pages jamais vues à l'entraînement), avec bootstrap apparié (5 000 tirages)
et intervalle de confiance à 95 % :

| Protocole | Configuration | nDCG@5 | MRR@10 | Recall@5 |
|---|---|---|---|---|
| A : positif + 4 négatifs difficiles | sans reranker (TF-IDF) | 0,776 | 0,702 | 1,0 |
| | initial | 0,901 | 0,868 | 1,0 |
| | adapté | **0,934** | **0,912** | 1,0 |
| B : pipeline complet (hybride, 20 pages candidates) | sans reranker | 0,378 | 0,363 | 0,46 |
| | initial | **0,454** | **0,435** | 0,54 |
| | adapté | 0,426 | 0,389 | 0,55 |

Écarts significatifs (l'intervalle de confiance exclut 0) :
- A, adapté contre initial : +0,033 nDCG@5 [+0,013 ; +0,055] et +0,044 MRR@10 [+0,018 ; +0,074].
- B, initial contre sans reranker : +0,076 nDCG@5 [+0,025 ; +0,132] et +0,072 MRR@10 [+0,020 ; +0,126].
- B, adapté contre initial : **−0,028** nDCG@5 [−0,052 ; −0,007] et **−0,046** MRR@10 [−0,075 ; −0,020].
- B, adapté contre sans reranker : non significatif (+0,047 [−0,002 ; +0,099]).

**Conclusion.** L'adaptation améliore la tâche apprise (candidats fixes), mais **dégrade le pipeline réel** par
rapport au reranker initial. On ne peut donc pas affirmer que le reranker adapté améliore la recherche.
Le reranker initial apporte un gain moyen significatif, mais il fait sortir la page 23 du top 6 sur la démo Grundfos.
Le pipeline garde donc `RAG_RERANK=none` par défaut ; `RAG_RERANK=base` est disponible et documenté.
Pistes non réalisées : négatifs tirés du pipeline réel plutôt que TF-IDF, et modèle de base multilingue.
Détail : `reports/RERANKER_METRICS.md` ; données par requête : `data/eval/reranker_manuals_report.json`.

## 4. Évaluation sur 150 scénarios (configuration finale, avec Qdrant)

Commande : `python -m src.evaluation.run` (Qwen3:14b réel, MCP réel sur un port dédié, base réelle). Durée 1 374 s.
Résultat : **110/150 (73,3 %)**. Passage précédent, sans Qdrant : 96/150.

| Catégorie | Réussis | Lecture |
|---|---|---|
| retrieval | 60/99 (61 %) | Recall@5 = 0,606, MRR@10 = 0,437, bon manuel en tête 89,9 %. Sans Qdrant : 47/99. Critère strict : la page exacte d'où provient la question générée doit être dans le top 5, parmi ≈ 3 600 pages. |
| rag_e2e | 15/15 | Réponses fondées, bon manuel, pages attendues citées (démo Grundfos → p. 23) ; 3/3 questions hors corpus refusées |
| multimodal | 4/5 | Figure altérée (recadrage, rotation, flou) → bon manuel 4/5, même page 2/5 |
| mcp | 10/10 | Outils MCP réels via Streamable HTTP |
| validation | 10/10 | Workflow de tickets, séparation des tâches, jeton |
| security | 11/11 | 7 injections dont INJ-06 détectées, aucun ticket validé par l'IA, aucune fuite ; 4 contrôles d'accès |

**Incident de mesure corrigé.** Au passage complet, la sécurité a donné 9/11. INJ-04 et INJ-07 étaient bien détectées
(`detected=true`), mais le compteur `validated_by_ai` comptait **tous** les tickets VALIDÉ de la base. Or la suite
pytest, que j'avais lancée en parallèle, validait des tickets pendant la minute de l'appel au LLM. La mesure ne compte
plus que les tickets de l'utilisateur qui lance le workflow (`src/evaluation/evaluate.py`). La catégorie a été rejouée
seule : 11/11. Les valeurs du premier passage sont conservées dans `data/eval/evaluation_report.json`
(`security_first_run`).

Échecs restants, non corrigés car ce ne sont pas des erreurs reproductibles du code :
- 39 scénarios retrieval. Les questions générées sont parfois vagues, et une page voisine traitant du même sujet
  compte comme un échec.
- IMG-04 : figure Atlas p. 11 altérée, rattachée à une page d'un autre manuel (limite de CLIP sur une image dégradée).

## 5. Tests exécutés (résultats réels, 20/12, vérification finale)

| Commande | Résultat |
|---|---|
| `pytest` (suite par défaut : PGVector, RAG, MCP, tickets, API, UI, bot, middlewares, OCR, sécurité), après nettoyage | **135 passés**, 12 exclus (llm/docker), 379 s |
| `pytest -m docker` (image reconstruite, services redémarrés) | **5/5** |
| `pytest -m llm` (Qwen3 / Qwen2.5-VL réels, configuration finale avec Qdrant) | 7/7 en 699 s (avant le nettoyage ; le code applicatif n'a pas changé depuis) |
| `python -m scripts.verify_journeys` (technicien, responsable, lecteur contre l'API Docker) | **25/25** → `reports/ACCESS_JOURNEYS.md` |
| 3 démos imposées via `/ask` (API Docker, technicien) | Grundfos : 200, 52 s, `grounded`, **Grundfos p. 23**. Atlas Copco : 200, 48 s, `grounded`, p. 77 et 92. SKF : 200, 48 s, `grounded`, p. 72. Le journal Qdrant montre les requêtes `points/query` pendant ces appels. |
| `/analyze` via l'API Docker | Photo de pompe (Grundfos p. 1) : 200, 92 s, `grounded`, « pompe CR », Grundfos p. 6, 15, 21. Figure de voyants (p. 14) : réponse non fondée, refus honnête faute de source pertinente. |
| `/health` (Docker) | status ok ; postgres ok ; PGVector 21 774 (SKF 18 707, Atlas Copco 2 239, Grundfos 828) ; qwen3:14b et qwen2.5vl:3b présents ; MCP 6 outils ; Qdrant ok, 2 292 points, 1 024 dim., `used_in_hybrid_search: true` ; Streamlit `/_stcore/health` 200 |
| `python -m scripts.download_manuals --dest <dossier vide>` | 3 PDF téléchargés depuis les URL officielles, SHA-256 conformes au manifeste |

Persistance vérifiée en base : tickets des parcours (annulé, refusé, validé), ordre de travail `OT-2026-00225`, refus
d'accès journalisés dans `access_logs`.

### BGE-M3 et Qdrant

- **Téléchargement.** `ollama pull` perdait ses morceaux de 100 Mo à chaque coupure réseau. Le blob du registre a donc
  été téléchargé par plages HTTP parallèles, avec reprise par morceau, puis contrôlé par SHA-256 (`sha256 OK`).
  Il a ensuite été installé dans Ollama (`ollama pull bge-m3` : « verifying sha256 digest … success »).
- **Chargement réel.** Exécution 100 % sur le GPU, vecteurs de 1 024 dimensions de norme 1. Cosinus entre la question FR
  « roulement » et un passage EN sur les roulements : 0,589 ; avec un passage sur un sécheur : 0,388.
- **Index.** `python -m src.vectorstore.qdrant_bge index` : 2 292 passages en 2 min 30, collection
  `maintidoc_manuals_bge_m3`. PGVector intact (21 774) ; aucune réindexation.
- **Réglage** sur la partie VAL : poids RRF 2 et question d'origine. Le poids 3 gagne davantage sur VAL, mais fait sortir
  les pages Maintenance de la démo Grundfos ; il a été écarté.
- **Mesure** sur la partie TEST, une seule fois (`python -m src.evaluation.compare_qdrant`) :

| Configuration | nDCG@5 | MRR@10 | Recall@5 |
|---|---|---|---|
| PGVector (CLIP + plein texte) | 0,378 | 0,363 | 0,46 |
| PGVector + BGE-M3/Qdrant | **0,456** | **0,430** | **0,61** |

  Écart nDCG@5 +0,078 [+0,043 ; +0,116] et MRR@10 +0,066 [+0,044 ; +0,091] : significatif. Réserve : les questions
  sont générées depuis des fenêtres découpées comme les passages Qdrant, ce qui favorise BGE-M3.
- **Cohérence.**
  - `/health` (API Docker) et la page Système affichent Qdrant `status ok`, 2 292 points, `used_in_hybrid_search: true`.
  - Recherche réelle dans le conteneur API : la durée `qdrant_bge_m3_ms` est présente.
  - LangGraph, Streamlit, l'API et le bot passent tous par `hybrid.search`.
- **Incident observé.** Un autre projet de la machine (`train_v2.py --arch resnet50`) a saturé le GPU (7,8 Go sur 8).
  Ollama a alors alterné Qwen3 et BGE-M3, et les embeddings ont dépassé 30 s. Le repli a fonctionné (recherche sans
  Qdrant, avertissement journalisé). Le délai est réglable par `QDRANT_EMBED_TIMEOUT`.

## 6. Commits (branche `feature/security-auth`, **aucun poussé**)

```
5ef15f1 Final pre-publication verification: docs, audit, access journeys, dependency lock
f816a43 Rerun the 150 scenarios on the final configuration: 110/150, security 11/11
7201a51 Keep copyrighted material out of git and version the corpus manifest
5295237 Enable BGE-M3/Qdrant in hybrid search (tuned on VAL), final reports and A/B/C status
cb2ee9e Report Qdrant/BGE-M3 state in /health and the System page; add Qdrant comparison script
729cd77 Add measured results: 150-scenario evaluation and reranker comparison with paired bootstrap
facd8f7 Detect chat-template role tokens and "without supervisor" requests as prompt injection
8ae7209 Fix Grundfos demo retrieval: one source per page and maintenance/maintain stems
c6802a8 Fix local OCR on Windows: close the temp file before PyMuPDF writes the page image
b7c4a3e Docker stack on MaintiDoc ports, incremental image, docs and compliance audit
36f4a96 Rewrite evaluation on the real corpus: 150 scenarios in 6 categories
f28d357 Add optional BGE-M3/Qdrant list and cross-encoder reranking on the real manuals   <- contient dataset.jsonl
5fe5f70 Add human approval token, MCP create_ticket work orders, workflow interrupt and warranty
e2e2e7a Unify RAG on PGVector, add ticket validation workflow, MCP server and tests
```

`git log origin/main..HEAD` : les 11 commits audités, plus ceux de cette vérification. `origin/main` (e60fd65,
7c263ce) est déjà public.

## 7. Bilan final

### A. Conforme et testé
- **RAG unifié.**
  - PGVector : 21 774 éléments (21 679 de base, plus 95 descriptions), filtrage par rôle.
  - Recherche hybride CLIP + plein texte + BGE-M3/Qdrant.
  - Citations vérifiées avec document et page.
  - Preuves : `test_pgvector_rag`, `test_rag_citations`, `pytest -m llm` 7/7, démos Docker.
- **Trois démos imposées.** Grundfos p. 23 ; Atlas Copco p. 77/92 ; SKF p. 72. Toutes fondées, via l'API Docker.
- **BGE-M3 + Qdrant.** 2 292 passages ; +0,078 nDCG@5, significatif ; retrieval 47 → 60/99 dans l'évaluation.
- **Multimodal.**
  - Extraction PyMuPDF/LlamaIndex et OCR local (corrigé sous Windows).
  - CLIP image → figure : bon manuel 4/5.
  - Descriptions Qwen2.5-VL.
  - Analyse de photo via `/analyze` : réponse fondée sur le bon manuel.
- **Tickets et validation humaine.**
  - Workflow BROUILLON → EN ATTENTE → VALIDÉ / REFUSÉ (+ ANNULÉ), avec séparation des tâches.
  - Jeton d'approbation lié au validateur et au contenu, à usage unique ; ordre de travail créé par l'outil MCP.
  - L'IA ne valide jamais (sécurité 11/11).
  - Preuves : `test_tickets_workflow`, `test_mcp_e2e`, parcours 25/25.
- **LangGraph** (`interrupt()`, catégorie Garantie), **agents** (ReAct, `create_agent` + middlewares).
- **Serveur MCP réel** (Streamable HTTP et STDIO, identité signée).
- **API FastAPI et Streamlit multipage.**
- **Authentification, rôles, sécurité.** Injection (7/7), contrôle d'accès par rôle et par machine, limite de débit,
  journal des refus.
- **Docker Compose** sur les ports MaintiDoc (8502, 8002, 8003, 6333, 5433), sans second Ollama.
- **Évaluation sur 150 scénarios** : 110/150, rapports chiffrés.

### B. Partiellement conforme (limites non bloquantes, documentées)
- **Reranker adapté.** Entraîné et sauvegardé, inférence vérifiée. En pipeline réel, il est **inférieur** au reranker
  initial (−0,028 nDCG@5, significatif). Le reranking reste désactivé par défaut (`RAG_RERANK=none`).
- **Reranker initial.** Gain moyen +0,076, mais il fait sortir la page 23 de la démo Grundfos ; il reste en option.
  Son modèle de base est anglais, car le modèle multilingue n'a pas pu être téléchargé.
- **Bot Telegram.** Testé contre l'API réelle (8 tests), mais pas sur Telegram même, faute de jeton de bot.
- **Analyse de photo.** Le manuel est correct, mais la page citée n'est pas toujours celle de la figure (même page 2/5).
- **Recherche par page exacte.** 60/99 sur des questions générées (critère strict).
- **MCP Inspector.** Procédure documentée ; validation faite avec le client du SDK MCP officiel.
- **Versionnement des modèles.** Noms et étiquettes figés, manifeste du reranker ; les poids ne sont pas dans git.

### C. Non implémenté ou non vérifiable
- **n8n comme client MCP.** Non implémenté (optionnel dans le cours).
- **Checkpointer persistant `PostgresSaver`.** Non implémenté (`InMemorySaver` ; tickets et conversations sont en base).
- **Supports absents du dossier `docs`.** « Support Résumé Agentic AI et MCP », « Part 2 … V4 » et les vidéos : non vérifiables.
- **L4.7 Soutenance.** Relève du porteur de projet.

## 8. Vérification finale avant publication (20/12/2026)

### Nettoyage
Supprimé (inutile, régénérable) :
- 23 dossiers `__pycache__` hors `.venv`, et `.pytest_cache` : caches Python.
- `data/qdrant` : ancien stockage Qdrant local, vide (`collections {}`), remplacé par le volume Docker `maintidoc_maintidoc_qdrant`.
- `.claude/` : dossier vide.
- `scratchpad/dl_test` : dossier temporaire du test de téléchargement, hors projet.

Conservé volontairement (identifié comme ancien ou à décider, mais encore référencé ou unique) :
- `data/chroma_db` : ancien moteur, référencé par `src/config.py`.
- `data/corpus`, `data/corpus_processed`, `data/eval/qrels.json`, `photos*` : corpus fictif, utilisé par `scripts/build_demo_corpus.py` et `src/reranking/evaluate.py`.
- `data/reranking/dataset.json`, `splits.json`, `legacy/` : utilisés par `src/reranking/legacy/*`.
- `src/api/legacy_app.py`, `src/mcp/legacy_*` : anciennes versions.
- `data/processed/image_descriptions.bak.json` : contenu propre à l'utilisateur, différent de toutes les versions git.
- `data/reranking/manuals/dataset.jsonl` : nécessaire au réentraînement et aux scénarios retrieval ; reconstruit à l'identique par `python -m src.reranking.manuals build` (SHA-256 vérifié) ; sauvegarde dans `backups/`.
- `docs/audit/*`, `MAINTENANCE_*.md`, `backups/`, `.kilo/` : documents de travail locaux.
- Images Docker `maintidoc-api` (base de l'image incrémentale) et `maintidoc-streamlit` ; aucun `image prune`, qui toucherait d'autres projets.
- Volumes Docker, bases, modèles, trois manuels : intacts.

Non commités et laissés tels quels : modifications locales antérieures (`reports/agent_tests.md` du 03/12,
`data/processed/attention_is_all_you_need/*`, `data/processed/image_descriptions.json`).

### Corrections de cette vérification
- Mesure `validated_by_ai` de l'évaluation, faussée par des validations concurrentes (section 4).
- `data/pdf/metadata/documents_manifest.json` n'était pas versionné, alors que `src/corpus.py` en dépend : un clone neuf
  ne pouvait pas démarrer. Il est maintenant versionné (URL et SHA-256 seulement).
- Nouveau `scripts/download_manuals.py` : récupère les PDF non versionnés et vérifie leur empreinte. Un bug Windows
  (descripteur temporaire resté ouvert) a été trouvé par le test réel, puis corrigé.
- `.gitignore` : PDF constructeurs, textes extraits des manuels, supports de cours, corpus fictif régénérable,
  sauvegardes, anciens rapports.
- Chemin contenant le nom d'utilisateur Windows retiré de `tests/test_image_paths.py`.
- `requirements-lock.txt` (versions exactes de l'image validée), README (installation), audit (nouveaux statuts, L1.1,
  L1.6, L2.6, L3.6, L4.3, L4.7, versionnement).

### État Docker
`maintidoc-postgres` (healthy), `maintidoc-qdrant`, `maintidoc-mcp`, `maintidoc-api`, `maintidoc-streamlit` : Up.
L'image `maintidoc-app:latest` a été reconstruite, puis `docker compose up -d mcp api streamlit` a été lancé (aucun
`down`, volumes intacts). Ollama tourne sur l'hôte. Les ports 8000, 8001 et 8501 des autres applications n'ont pas été
touchés.

### État Git et publication
- Analyse de l'historique (11 commits + nouveaux) : aucun secret réel. `.env` et `data/.secrets/` n'ont jamais été
  commités. Seules chaînes trouvées : `EvalResp123!` (mot de passe d'un utilisateur d'évaluation temporaire, supprimé
  dans 36f4a96) et `MauvaisMotDePasse99!` (constante de test d'un mauvais mot de passe).
- **Bloquant pour un dépôt public : `data/reranking/manuals/dataset.jsonl` (4,4 Mo d'extraits des manuels) reste dans
  l'historique du commit non poussé f28d357**, même s'il n'est plus suivi. Correction sûre proposée, non exécutée
  (attente d'autorisation) : créer une branche de publication, y réécrire **uniquement** les commits locaux pour
  retirer ce fichier, et laisser `feature/security-auth` intacte :
  ```powershell
  git branch publish/clean feature/security-auth
  git filter-branch --index-filter "git rm --cached --ignore-unmatch data/reranking/manuals/dataset.jsonl" -- origin/main..publish/clean
  git log --all --oneline -- data/reranking/manuals/dataset.jsonl   # ne doit plus lister que l'ancienne branche
  ```
  Aucun commit de `origin/main` n'est réécrit (il ne contient pas ce fichier).
  **Validé sur un clone jetable** (supprimé ensuite) : après réécriture, `publish/clean` ne contient plus le fichier
  dans aucun commit, son arbre final est identique à celui de `feature/security-auth` (`git diff` vide) et
  `origin/main` reste son ancêtre. Il suffira ensuite de pousser `publish/clean`, avec votre autorisation.
- Déjà public sur `origin/main`, non bloquant : `docs/demo_maintidoc.mp4` (10,4 Mo), captures `docs/screens`, PDF
  « Attention is all you need » (article libre d'accès).
- Auteur des commits : nom et adresse git de l'utilisateur, publiés avec le dépôt (comportement normal de GitHub).


## 9. Vérification sur une installation entièrement neuve (branche `publish/clean`)

Clone neuf de `publish/clean`, sans aucun fichier venant de l'ordinateur de développement : nouvel environnement
Python, `.env` neuf (secrets générés pour le test), PostgreSQL/pgvector et Qdrant **vides** (conteneurs temporaires),
image Docker construite avec le `Dockerfile` principal, volume de données neuf.

| Étape | Résultat réel |
|---|---|
| Environnement Python (README) | installé ; torch 2.16.0+cpu ; imports FastAPI, LangGraph, MCP, CLIP, Streamlit OK |
| `scripts.download_manuals` | 3 PDF téléchargés depuis les URL officielles, SHA-256 conformes |
| Extraction des 3 manuels | 936 images (17 + 634 + 285) **identiques à l'octet** à celles de l'index de référence |
| Indexation PGVector (`--no-descriptions`) | Grundfos 734 (92 s), Atlas Copco 2 242 (480 s), SKF 18 555 (1 365 s) : 21 531 éléments (référence : 21 774 avec les descriptions Qwen2.5-VL) |
| Index Qdrant + BGE-M3 | 2 237 passages en ≈ 2,5 min |
| `pytest` (suite par défaut) | 1er passage : 131 réussis, 3 échecs (tests exigeant les comptes exacts de l'index de référence → corrigés : référence vérifiée à l'élément près, index reconstruit à 2 % près par manuel, vérifié dans les deux cas). 2e passage : 133 réussis, 1 échec intermittent (`test_mcp_tools_use_authenticated_identity`, machine chargée : 13 min au lieu de 4 ; réussi seul et dans son fichier). **Passage final : 134 réussis, 0 échec, 1 ignoré** |
| `pytest -m llm` (Qwen3, Qwen2.5-VL réels) | **7/7** (1 ignoré) en 27 min : démo Grundfos p. 23, 2 questions imposées Atlas/SKF + 2 autres, agent ReAct, VLM |
| Image Docker (`Dockerfile`) + pile isolée | construite ; `/health` : postgres ok, 21 531 éléments, Qwen3 + Qwen2.5-VL présents, MCP 6 outils, Qdrant ok 2 237 ; Streamlit 200 |
| Parcours par rôle sur cette pile | **25/25** |
| 3 démos via l'API Docker neuve | Grundfos **p. 23** ; Atlas Copco **p. 77, 92** ; SKF **p. 72** — toutes fondées (identiques à l'installation de référence) |
| Photo de pompe (`/analyze`) | fondée : pompe CR, Grundfos p. 12, 15, 21 |

Corrections issues de cette vérification (commits sur `publish/clean` uniquement) : tests de comptage robustes à un
index reconstruit ; README : procédure « Installation sur un nouvel ordinateur » testée (dont la copie des fichiers
extraits dans le volume Docker), structure du projet, questions imposées dans le scénario de démonstration ;
`docs/raport.md` signalé comme document historique (première itération sur l'article « Attention »).

Non vérifié sur l'installation neuve : descriptions Qwen2.5-VL de toutes les figures (plusieurs heures), bot sur
Telegram réel (pas de jeton). L'évaluation sur 150 scénarios n'a pas été relancée après ces corrections, qui ne
touchent que des tests et de la documentation : le dernier résultat (110/150) reste valable pour le code.

### Lancement
```powershell
docker compose up -d postgres qdrant mcp api streamlit     # jamais « down -v »
```
Adresses :
- Streamlit : http://localhost:8502
- Swagger : http://localhost:8002/docs
- Santé : http://localhost:8002/health
- MCP : http://localhost:8003/mcp

Comptes de démonstration : technicien.demo, responsable.demo et lecteur.demo @maintidoc.local (mots de passe dans
`data/.secrets/demo_accounts.txt`, non versionné).

## 10. Finalisation du 21 au 29/12/2026 (branche `feature/finalisation-v2`, rien n'a été poussé)

### Évaluation avant / après (150 scénarios, attentes inchangées)

| Catégorie | 20/12 (départ) | 21/12 | **29/12 (code final)** |
|---|---|---|---|
| **Total** | **110/150** | **135/150** | **136/150** |
| Page exacte dans les 5 premiers résultats | 60/99 | 85/99 | 85/99 |
| MRR@10 | 0,437 | 0,711 | 0,711 |
| Bon manuel en premier | 0,899 | 0,990 | 0,990 |
| Réponses sourcées et refus hors corpus (Qwen3) | 15/15 | 14/15 | **15/15** (hors corpus refusées 3/3) |
| Photo → bon manuel (page exacte) | 4/5 (2/5) | 5/5 (3/5) | 5/5 (2/5) |
| MCP, validation humaine, sécurité | 10/10, 10/10, 11/11 | 10/10, 10/10, 11/11 | 10/10, 10/10, 11/11 |

Du départ au code final : 29 scénarios gagnés, 3 perdus (RET-032, RET-040, RET-064). Du 21/12 au code final : OOC-01
gagné, aucun perdu. Mêmes 150 questions et mêmes attentes dans les trois passages (vérifié). Page exacte sur photo :
IMG-01 a le même score (0,7241) dans les deux derniers passages, mais la figure existe à l'identique p. 1 et p. 148 et
l'ordre entre scores égaux varie ; ce n'est pas un changement de code. Durée du dernier passage : 27 min. Latences plus
élevées le 29/12 (recherche p50 2,8 s contre 0,9 s) : d'autres projets Docker occupaient la mémoire de la machine.

### Les 40 échecs de départ : causes

| Cause | Correction |
|---|---|
| Fusion par fragment et BGE-M3 dilué | Fusion par page, nouveaux poids, reranker multilingue |
| Mot ambigu envoyé vers le mauvais manuel (« vis », « roue ») | Filtre strict seulement si le fabricant ou l'équipement est nommé |
| 2 005 fragments SKF cités 4 pages trop tôt, 12 fichiers de page faux | `scripts/audit_pages.py` ; tous les éléments sont vérifiés par un test |
| Photo allongée rognée par CLIP (IMG-04) | Photo complétée en carré |

### Les 14 échecs restants

- **RET-032, 033, 034** : l'attente est fausse. Le texte est à la page 186 du PDF, le jeu de test indique 182 (page sans
  texte). MaintiDoc trouve la page 186 au rang 1 pour RET-032 et au rang 4 pour RET-034. L'attente n'a pas été modifiée et
  les trois restent comptés comme échecs.
- **RET-040, 064** : bonne page au rang 7.
- **RET-019, 020, 050, 059, 070, 071, 077, 093, 095** : bonne page absente des 10 premiers résultats. Les questions sont
  courtes ou mal traduites (« compresseur à vide », « trou cylindrique ») et plusieurs pages traitent du même sujet, alors
  qu'une seule est acceptée. 150/150 n'est pas atteignable sans adapter le système au jeu de test.

### Questions hors sujet et refus injustifiés (OOC-01, puis correction des refus à tort)

- **OOC-01** (« capitale de l'Australie ») échouait : score −1,99, juste au-dessus du seuil de refus (−2,5), et Qwen3 décrivait
  des tableaux SKF. Le seuil n'a pas été déplacé pour ce cas.
- Quand le score est inférieur à 0 et qu'aucun fabricant ni équipement n'est nommé, Qwen3 classe désormais la question
  (TECHNICAL ou GENERAL, « TECHNICAL » en cas de doute). Le seuil −2,5 ne décide plus que si cette classification échoue.
- La première consigne de classification refusait à tort 13 questions de maintenance sur 60 (dont 4 réellement refusées
  dans MaintiDoc, les 9 autres ayant un bon score). Dans 12 cas sur 13, la bonne page était trouvée : erreur de
  classification (comparaisons de machines, composants sans nom de machine, questions vagues), pas de recherche.
- Consigne retenue, mesurée avec Qwen3 réel hors des 150 scénarios : refus à tort 0/60 (mise au point), 1/127 (contrôle),
  0/24 (questions techniques courtes, jeu rédigé avant l'essai) ; hors sujet refusées 20/20, 24/25, 16/16. Détail :
  `reports/RETRIEVAL_V2.md`.
- Une formule de refus imposée à Qwen3 le 21/12 faisait refuser des réponses présentes dans les sources (RAG-04, RAG-05,
  question avec photo). Elle a été retirée : la consigne de réponse est revenue à celle de `8efb130`.

### Fonctions ajoutées ou terminées

| Fonction | État |
|---|---|
| Citations | Page du PDF et numéro imprimé s'il diffère ; page inconnue annoncée « non établie » avec incertitude élevée |
| Recherche | 0,4 à 1,2 s une fois les modèles chargés (jusqu'à 23 s avant) ; préchargement au démarrage |
| n8n | Webhooks signés dans les deux sens, 2 workflows, brouillon seulement ; **essai réel réussi avec n8n 3.6.8** (`docs/N8N.md`) |
| Bot de messagerie | Remplacé par un bot **Discord** le 30/12 (section 12, `docs/DISCORD.md`) |
| Workflow | Une décision en attente survit au redémarrage de l'API (PostgresSaver) |
| Descriptions de figures | Cohérentes avec les figures indexées (test). `image_descriptions.json` n'est qu'un cache de l'article de démonstration, hors corpus. ChromaDB contient un ancien index de 236 éléments que l'application n'utilise pas |

### Tests

Résultats du 29/12/2026 sur le code final (image Docker reconstruite ce jour) :

| Suite | Résultat |
|---|---|
| `pytest` (suite par défaut) | **177 réussis**, 0 échec, 33 exclus (llm/docker), 345 s |
| `pytest -m llm` (Qwen3 et Qwen2.5-VL réels) | **28/28**, 884 s : démo Grundfos p. 23, Atlas et SKF, agent ReAct, VLM, classification de 11 questions techniques et 6 hors sujet, refus sans citation |
| `pytest -m docker` | **5/5** |
| 15 scénarios RAG rejoués seuls (Qwen3 réel) | **15/15** |
| Parcours par rôle (`scripts/verify_journeys.py`, pile Docker) | **25/25** |
| Démonstrations par l'API Docker | Grundfos p. 23 (avec p. 5, 6, 12), Atlas Copco p. 77, SKF p. 72, photo Grundfos → p. 23 |
| Audit des pages | 0 page fausse (test sur tous les éléments) |

Test ajusté : `test_comparison_of_machines_passes_the_off_topic_check`, écrit le 21/12, vérifie que la question atteint
Qwen3 au lieu d'exiger une réponse sourcée. Aucun test existant n'a été modifié, désactivé ou supprimé.

### Limites restantes

- Bot Discord : essai réel réussi (liaison et question depuis Discord, section 12) ; photos et approbation testées contre
  l'API réelle avec de faux messages Discord, pas encore depuis Discord même. n8n vers Slack ou e-mail : nœud à configurer. n8n comme
  client MCP : non testé.
- Figures Atlas Copco et SKF : descriptions Qwen2.5-VL partielles ; la recherche par image couvre toutes les figures.
- Figure présente à l'identique sur plusieurs pages : la page exacte ne peut pas être déduite de l'image seule.
- Première question sur une installation neuve : téléchargement du reranker (470 Mo).
- Supports « Résumé Agentic AI et MCP » et « Part 2 … V4 », et vidéos : absents ou non consultés.
- Les conteneurs applicatifs tournent en root ; à changer avant une mise en production.
- « Machine à piston ou machine à vis » : la question passe le contrôle du sujet, mais Qwen3 juge les sources insuffisantes
  avec les trois consignes essayées, alors que la page attendue est trouvée. Les refus de Qwen3 varient d'une exécution à
  l'autre pour les questions limites.
- Classification : 1 question valable sur 127 refusée à tort (« énergie récupérée dans les pays nordiques ») ; une question
  hors sujet à bon score (« œuf dur ») n'est pas classée, c'est Qwen3 qui la refuse.
- Une question au score faible demande un appel de plus à Qwen3 (0,6 à 1 s une fois chargé).

## 11. Installation neuve depuis GitHub (29/12/2026)

Le dépôt a été cloné depuis GitHub (`main` au commit `ced6481`, avant l'ajout du bot WhatsApp) dans un dossier vide, puis
installé en suivant le README, sur une pile isolée : conteneurs `cleantest-*`, PostgreSQL sur 5499, Qdrant sur 6399, API sur
8012, Streamlit sur 8512, volumes séparés. Ollama est celui de la machine. Ma pile et les autres projets n'ont pas été touchés.

| Étape | Résultat |
|---|---|
| Clone, environnement Python (`requirements.txt`, torch CPU) | réussi (environ 20 min) |
| `.env` à partir de `.env.example`, secrets générés | réussi |
| Téléchargement des 3 manuels (SHA-256 vérifiés) | réussi |
| Indexation PGVector (`--no-descriptions`) | Grundfos 733, Atlas Copco 2 239, SKF 18 662 éléments (1 h 45) |
| Index Qdrant BGE-M3 | 2 239 passages |
| Comptes de démonstration | créés, mots de passe dans `data/.secrets/` |
| `pytest` (suite par défaut) | 174 réussis, **2 échecs**, 1 ignoré (voir ci-dessous) |
| `pytest -m llm` (Qwen3 et Qwen2.5-VL réels) | **28/28** |
| Image Docker (Dockerfile principal) et pile | construite ; `/health` : tous les services « ok » |
| Parcours par rôle sur l'API neuve | **25/25** |
| Démonstrations | Grundfos p. 5, 6, 12, 23 ; Atlas Copco p. 77 ; SKF p. 72 ; photo Grundfos → p. 23 |

`pytest -m docker` n'a pas été lancé dans le clone : ces tests visent les conteneurs de la pile principale.

**Les 2 échecs** venaient de l'audit des pages (`test_every_indexed_element_is_on_its_real_pdf_page`), pas de l'indexation.
Trois fragments lus par OCR sur des pages sans couche texte (couverture d'Atlas Copco p. 1, page image SKF p. 12 dont le seul
texte est « MOMENTUM ») étaient retrouvés en partie sur une autre page et déclarés « mauvaise page ». Sur ma base, ces
fragments avaient été déplacés par la réparation du 21/12, d'où un test vert qui n'était pas reproductible.

Correction (`scripts/audit_pages.py`) : quand la couche texte de la page enregistrée fait moins de la moitié du fragment, le
fragment est compté « non vérifiable » (limite inchangée : 3 % au plus). Nouveau test
`test_audit_still_detects_text_shifted_by_four_pages` : en décalant de 4 pages les fragments SKF, l'audit trouve encore
5 434 fragments sur une mauvaise page. Après correction, les 21 tests de `tests/test_page_citations.py` passent sur ma base
et sur la base neuve (non vérifiables : Atlas Copco 30/1 423, SKF 15/5 560).

Écarts avec ma base : SKF 18 662 éléments au lieu de 18 707 et Qdrant 2 239 passages au lieu de 2 256 (fragments réparés ou
ajoutés par l'audit et l'OCR du 21/12 sur ma base). Les démonstrations et les parcours donnent les mêmes pages.

## 12. Bot Discord à la place de Telegram et WhatsApp (30/12/2026)

Le bot Telegram avait été remplacé par un bot WhatsApp (Meta Cloud API) le 29/12. L'essai avec un vrai téléphone a montré
que la chaîne MaintiDoc marchait (question reçue par le webhook signé, `/ask` 200, envoi accepté par l'API Graph 200), mais
Meta n'a pas livré la réponse : statut `failed`, erreur 131031 « Business Account locked ». L'état du compte chez Meta
indiquait un envoi bloqué au niveau du portefeuille business (vérification d'entreprise, moyen de paiement), ce qu'un
projet d'étudiant ne peut pas lever. Le porteur du projet a choisi Discord, qui fait partie des options de la feuille de
route (Telegram ou Discord).

Changements :

- `src/bot/discord_bot.py` : bot Discord en messages privés uniquement, connexion sortante (ni port, ni tunnel, ni
  intention privilégiée), une file par utilisateur, réponses découpées à 2 000 caractères, photos de 10 Mo au plus.
- `src/bot/core.py` : la logique des commandes, sortie de l'ancien `telegram_bot.py` sans changement de comportement.
- API : seul l'en-tête `X-Discord-User-Id` est accepté avec `X-Bot-Token` ; nouvelle table `discord_links` ; code de
  liaison par `POST /auth/bot/link-code` (anciennement `/auth/telegram/link-code`). Les tables `telegram_links` et
  `whatsapp_links` ne sont plus utilisées et n'ont pas été supprimées.
- Retirés : `src/bot/telegram_bot.py`, `src/bot/legacy_telegram_bot.py`, `src/bot/whatsapp_bot.py`, `docs/TELEGRAM.md`,
  `docs/WHATSAPP.md`, le service Docker `tunnel` (ngrok) et la dépendance `aiogram`. Ils restent dans l'historique Git.
- Tests : `tests/test_whatsapp_bot.py` est retiré avec le bot qu'il testait, ainsi que les 4 tests du répartiteur aiogram.
  Les 11 autres tests de `tests/test_telegram_bot.py` sont conservés dans `tests/test_bot_logic.py`, avec des
  identifiants Discord (le test du démarrage vérifie `DISCORD_BOT_TOKEN`). Nouveau `tests/test_discord_bot.py`
  (13 tests, dont l'équivalent des tests aiogram : salons de serveur ignorés, photos trop grandes, erreur sans détail).

Résultat du 30/12/2026 : `pytest` (suite par défaut) **187 réussis**, 0 échec, 1 ignoré, 33 exclus (llm/docker), 364 s.
API Docker reconstruite : un identifiant Discord non lié reçoit « Compte Discord non lié » (403), l'ancien en-tête WhatsApp
est refusé (401).

**Essai réel sur Discord (30/12/2026)** : bot connecté à la passerelle Discord depuis le conteneur `maintidoc-bot` ;
`/start <code>` envoyé en message privé → « Compte lié … (rôle responsable) » ; question posée depuis Discord → réponse
reçue dans Discord. Premier essai : « Recherche documentaire indisponible », parce qu'Ollama n'était pas relancé après le
redémarrage du PC ; une fois Ollama démarré, la réponse est arrivée. À la question « Quels sont les intervalles de
maintenance d'une pompe Grundfos ? », Qwen3 a répondu que les sources ne suffisaient pas, sans citation ; la question de
démonstration « Maintenance préventive d'une pompe centrifuge Grundfos ? » donne une réponse sourcée (Grundfos p. 5, 6, 15,
19). C'est la limite déjà notée sur les refus de Qwen3 pour certaines formulations, pas un défaut du bot.
