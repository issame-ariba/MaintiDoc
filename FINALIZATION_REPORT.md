# MaintiDoc — rapport de finalisation

Date : 2026-12-20 · Branche : `feature/security-auth` (commits locaux, **rien n'a été poussé**).
Conformité exigence par exigence : `docs/AUDIT_CONFORMITE_PROFESSEUR.md`.
Rapports générés : `reports/EVALUATION_REPORT.md`, `reports/RERANKER_METRICS.md`, `reports/QDRANT_BGE_METRICS.md`.

> État final du 20/12/2026 : voir la section 7.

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

## 4. Évaluation sur 150 scénarios

Commande : `python -m src.evaluation.run` (Qwen3:14b réel, MCP réel sur un port dédié, base réelle). Durée 1 104 s.
Résultat : **96/150 (64 %)**.

| Catégorie | Réussis | Lecture |
|---|---|---|
| retrieval | 47/99 (48 %) | Recall@5 = 0,475, MRR@10 = 0,377, bon manuel en tête 89,9 %. Critère strict : la page exacte d'où provient la question générée doit être dans le top 5, parmi ≈ 3 600 pages. |
| rag_e2e | 15/15 | Réponses fondées, bon manuel, pages attendues citées (démo Grundfos → p. 23) ; 3/3 questions hors corpus refusées |
| multimodal | 4/5 | Figure altérée (recadrage, rotation, flou) → bon manuel 4/5, même page 2/5 |
| mcp | 10/10 | Outils MCP réels via Streamable HTTP |
| validation | 10/10 | Workflow de tickets, séparation des tâches, jeton |
| security | 10/11 → 11/11 après correctif | INJ-06 corrigé puis rejoué seul (la campagne complète n'a pas été relancée) |

Échecs restants, non corrigés car ce ne sont pas des erreurs reproductibles du code :
- 52 scénarios retrieval. Les questions générées sont parfois vagues (« Comment identifier les SKF produits ? »), et
  une page voisine traitant du même sujet compte comme un échec.
- IMG-04 : figure Atlas p. 11 altérée, rattachée à une page d'un autre manuel (limite de CLIP sur une image dégradée).

## 5. Tests exécutés (résultats réels, 20/12)

| Commande | Résultat |
|---|---|
| `pytest` (suite par défaut : PGVector, RAG, MCP, tickets, API, UI, bot, middlewares, OCR, sécurité) | 135 passés, 12 exclus (llm/docker), au commit facd8f7 |
| `pytest -m docker` (pile reconstruite, Qdrant vérifié dans `/health`) | 5/5 |
| `pytest -m llm` (Qwen3 / Qwen2.5-VL réels, configuration finale avec Qdrant) | 7/7 en 699 s : démo Grundfos p. 23, 4 questions Atlas/SKF dont les 2 imposées, agent ReAct, VLM |
| `pytest tests/test_input_validator.py` | 14/14 |
| `/ask` via l'API Docker, configuration finale avec Qdrant | 200, 103 s, `grounded=True`, Grundfos p. 23, `qdrant_bge_m3_ms` présent. Avant Qdrant : 200, 54 s, `grounded=True`, citation unique Grundfos p. 23. Le contenu (fuites d'étanchéité, moteur, filtres, protection) est conforme à la page 23. |
| `/analyze` via l'API Docker (figure Grundfos p. 20) | 200, 81 s, `grounded=True`, citations Grundfos p. 28 et 30 : bon manuel, mais pas la page de la figure |
| `/health` (Docker) | postgres ok ; PGVector 21 774 (SKF 18 707, Atlas Copco 2 239, Grundfos 828) ; qwen3:14b et qwen2.5vl:3b présents ; MCP avec 6 outils |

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

## 6. Commits (branche `feature/security-auth`, non poussés)

```
facd8f7 Detect chat-template role tokens and "without supervisor" requests as prompt injection
8ae7209 Fix Grundfos demo retrieval: one source per page and maintenance/maintain stems
c6802a8 Fix local OCR on Windows: close the temp file before PyMuPDF writes the page image
b7c4a3e Docker stack on MaintiDoc ports, incremental image, docs and compliance audit
36f4a96 Rewrite evaluation on the real corpus: 150 scenarios in 6 categories
f28d357 Add optional BGE-M3/Qdrant list and cross-encoder reranking on the real manuals
5fe5f70 Add human approval token, MCP create_ticket work orders, workflow interrupt and warranty
e2e2e7a Unify RAG on PGVector, add ticket validation workflow, MCP server and tests
```

Vérifications faites : recherche de motifs de secrets (clés API, jetons GitHub, AWS, clés privées, jetons de bot
Telegram, mots de passe en clair) dans `git diff e2e2e7a~1 HEAD` : aucun. Mots de passe uniquement via variables
d'environnement.

Fichiers volontairement non commités : `.env`, `data/.secrets/`, `backups/`, `.kilo/`, PDF (`docs/`, `data/pdf/`),
modèles entraînés (`data/reranking/models/`), fichiers extraits `data/processed/*`. Restent aussi hors commit des
fichiers antérieurs à ce travail : `docs/ARCHITECTURE.md` (architecture dépassée), `docs/audit/*`,
`MAINTENANCE_*.md`.

Point à décider avant un push : `data/reranking/manuals/dataset.jsonl` (4,6 Mo) contient des extraits des manuels
constructeurs. Il est utile pour la reproductibilité, mais à retirer si le dépôt doit être public.

## 7. Bilan final

### A. TERMINÉ ET TESTÉ
- **RAG unifié.**
  - PGVector : 21 774 éléments (21 679 de base, plus 95 descriptions), filtrage par rôle.
  - Recherche hybride CLIP + plein texte + BGE-M3/Qdrant.
  - Citations vérifiées avec document et page.
  - Preuves : `test_pgvector_rag`, `test_rag_citations`, `pytest -m llm` 7/7, `/ask` via Docker → Grundfos p. 23.
- **Trois démos imposées.** Grundfos p. 23 ; Atlas et SKF fondées sur le bon manuel. Preuve : `pytest -m llm`.
- **BGE-M3 + Qdrant.** 2 292 passages ; +0,078 nDCG@5, significatif. Preuves : `reports/QDRANT_BGE_METRICS.md`, `/health`.
- **Multimodal.**
  - Extraction PyMuPDF/LlamaIndex et OCR local (corrigé sous Windows).
  - CLIP image → figure : bon manuel 4/5.
  - Descriptions Qwen2.5-VL.
  - Analyse de photo via `/analyze` : réponse fondée sur le bon manuel.
- **Tickets et validation humaine.**
  - Workflow BROUILLON → EN ATTENTE → VALIDÉ / REFUSÉ (+ ANNULÉ), avec séparation des tâches.
  - Jeton d'approbation lié au validateur et au contenu, à usage unique ; ordre de travail créé par l'outil MCP `create_ticket`.
  - L'IA ne valide jamais.
  - Preuves : `test_tickets_workflow`, `test_mcp_e2e`, `test_api`, évaluation validation 10/10.
- **LangGraph.** Graphe d'états, `interrupt()` pour la revue humaine, catégorie Garantie (outil local `consulter_garantie`). Preuve : `test_workflow`.
- **Agents.** ReAct (12 outils) et `create_agent` avec middlewares. Preuves : `test_agent_react`, `test_middleware_agent`, test LLM ReAct.
- **Serveur MCP réel.** Streamable HTTP et STDIO, identité signée. Preuves : client SDK officiel, évaluation MCP 10/10.
- **API FastAPI et Streamlit multipage.** Preuves : `test_api`, `test_streamlit_ui`, `pytest -m docker`.
- **Sécurité.** Injection de prompt (7/7 attaques détectées), contrôle d'accès, limite de débit. Preuves : `test_input_validator`, évaluation sécurité.
- **Docker Compose** sur les ports MaintiDoc (8502, 8002, 8003, 6333, 5433), sans second Ollama. Preuve : `pytest -m docker` 5/5.
- **Évaluation sur 150 scénarios** et rapports chiffrés.

### B. IMPLÉMENTÉ MAIS NON ENTIÈREMENT VALIDÉ
- **Reranker adapté.** Entraîné et sauvegardé, inférence vérifiée. En pipeline réel, il est **inférieur** au reranker
  initial (−0,028 nDCG@5). Le reranking reste donc désactivé par défaut (`RAG_RERANK=none`).
- **Reranker initial.** Gain moyen +0,076, mais il fait sortir la page 23 de la démo Grundfos ; il reste en option.
  Son modèle de base est anglais, car le modèle multilingue n'a pas pu être téléchargé.
- **Bot Telegram.** Testé contre l'API réelle (8 tests), mais pas sur Telegram même, faute de jeton de bot.
- **Analyse de photo.** Le manuel est correct, mais la page citée n'est pas toujours celle de la figure. L'évaluation
  multimodale donne la même page dans 2 cas sur 5.
- **Recherche par page exacte.** 47/99 sur des questions générées (critère strict).
- **MCP Inspector.** Procédure documentée ; validation faite avec le client du SDK MCP officiel.
- **INJ-06.** Corrigé et rejoué seul ; la campagne de 150 scénarios n'a pas été relancée depuis.

### C. NON TERMINÉ OU BLOQUÉ
- **n8n comme client MCP.** Non implémenté (optionnel dans le cours).
- **Checkpointer persistant `PostgresSaver`.** Non implémenté (`InMemorySaver` ; tickets et conversations sont, eux, en base).
- **Supports absents du dossier `docs`.** « Support Résumé Agentic AI et MCP », « Part 2 … V4 » et les vidéos : impossibles à vérifier.
- **Push GitHub.** Non fait, en attente d'autorisation, et décision à prendre sur `data/reranking/manuals/dataset.jsonl`
  (extraits des manuels).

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
