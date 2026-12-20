# Audit de conformité aux supports du professeur — MaintiDoc

Date de l'audit : 19-20 décembre 2026 · Branche `feature/security-auth`

## 1. Supports examinés

| Support demandé | Présent dans `docs/` | Lu |
|---|---|---|
| Feuille de route du projet IA Générative Multi Modale et Agentique (Pr. M. Youssfi, 5 p.) | oui (`Feuille de route … .pdf` + `.txt`) | oui, intégralement |
| RAG Multi Modal Agentique (Activité — Partie I, 3 p.) | oui (`Activite_RAG_Multimodal_Agentique.pdf` + `.txt`) | oui, intégralement |
| Projet IA Générative Multi-Modale (support de cours, 154 p.) | oui (`Projet  IA Générative Multi-Modale.pdf` + `.txt`) | oui, par recherche ciblée : LangChain `create_agent` et middlewares (p. 50-70), LangGraph et checkpointers, MCP (FastMCP, Streamable HTTP, MCP Inspector, client `MultiServerMCPClient`, p. 135-145), n8n |
| Support Résumé Agentic AI et MCP — Pr. YOUSSFI | **absent** | **impossible à vérifier** |
| Part 2 — IA Générative Multi-Modale — Modèles génératifs V4 | **absent** | **impossible à vérifier** |
| Vidéos YouTube (5 liens) et dépôt `mohamedYoussfi/mcp-demo` | non cités dans les supports présents (seul lien vidéo trouvé : démo n8n) | **non consultés** : aucun accès vidéo ; le code du dépôt mcp-demo est reproduit dans le support de cours (p. 139-141), qui a servi de référence |

Le scénario SAV « Documentation et photo / Garantie » avec l'outil local `consulter_garantie` n'apparaît dans
aucun support présent : il provient vraisemblablement d'un support absent. Il a été implémenté d'après la
description de la consigne (voir ligne correspondante), sans pouvoir en vérifier les détails exacts.

## 2. Décisions d'architecture et écarts assumés

- **Corpus : 3 manuels réels** (Grundfos CR/CRI/CRN/CRT, Atlas Copco Compressed Air Manual 9e éd., SKF Bearing
  Maintenance Handbook) au lieu des « 30 à 50 documents » de la feuille de route : choix explicite du porteur de
  projet. L'article « Attention is all you need » (conseillé par l'Activité pour démarrer) est archivé dans
  `data/pdf/archive/`. Ces PDF alimentent le RAG ; **aucun modèle n'est entraîné ni affiné sur eux** (seul le
  petit reranker est adapté, voir §3).
- **Deux moteurs vectoriels, rôles distincts.** L'Activité impose PGVector ; la feuille de route impose
  Qdrant + BGE-M3. La base multimodale principale reste PGVector, avec 21 679 éléments CLIP : texte,
  tableaux, images et descriptions. Elle n'a pas été réindexée. Qdrant contient des passages de page encodés
  par BGE-M3 (servi par Ollama). Ils forment une troisième liste fusionnée par RRF, aux mêmes métadonnées
  de page.
- **VLM : Qwen2.5-VL-3B** au lieu de 7B (la feuille de route dit « par exemple ») : 8 Go de VRAM partagés avec Qwen3:14b.
- **Encodeur image : CLIP ViT-B-32 (LAION)**, anglais. La feuille de route demande un « encodeur multilingue
  compatible CLIP ». Les questions françaises sont traduites en mots-clés anglais avant la recherche
  (glossaire et réécriture par Qwen3).
- **Reranker initial : `cross-encoder/ms-marco-MiniLM-L-12-v2`** (anglais) au lieu du multilingue
  `mmarco-mMiniLMv2` prévu : le téléchargement de 470 Mo depuis Hugging Face plafonnait à ≈ 38 Ko/s et n'a pas
  abouti. Le modèle anglais était déjà en cache local. Le reranker reçoit donc la requête traduite en anglais,
  ce qui est cohérent avec un corpus anglais. Le modèle multilingue reste sélectionnable
  (`RERANKER_BASE_MODEL`).

## 3. Tableau de conformité

Légende : **TERMINÉ ET TESTÉ** · **PARTIELLEMENT IMPLÉMENTÉ** · **NON IMPLÉMENTÉ** · **IMPOSSIBLE À VÉRIFIER**

| Exigence | Source et page | État actuel | Problème (constaté à l'audit) | Correction effectuée | Test |
|---|---|---|---|---|---|
| Document technique de maintenance (texte, images, tableaux) | Activité p.1 §2.1 | TERMINÉ ET TESTÉ | Corpus initial = article Transformers | 3 manuels constructeurs, manifeste SHA-256, ancien PDF archivé | `tests/test_corpus_manifest.py` |
| Extraction LlamaIndex (texte, images, tableaux) | Activité p.1 §2.2 | TERMINÉ ET TESTÉ | Texte rangé par numéro de page **imprimé** → pages SKF décalées (0 % exactes) | `extract_pdf.py` corrigé ; `scripts/fix_page_numbers.py` (5 699 fragments réalignés, 99,6 % exacts, sans recalcul d'embeddings) | `tests/test_pgvector_rag.py` (pages), extraction réelle d'un PDF déposé (36 p., 17 images, 43 tableaux) |
| PyMuPDF + OCR local si nécessaire | Feuille de route p.2 (étape 1) | TERMINÉ ET TESTÉ | OCR (RapidOCR ONNX local, repli Tesseract puis Qwen2.5-VL) en échec sous Windows : `NamedTemporaryFile` encore ouvert pendant `pix.save()` | `extract_pdf.py` : fichier temporaire créé par `mkstemp`, descripteur fermé avant écriture, suppression garantie | `tests/test_ocr_extraction.py` (page scannée sans couche texte → texte reconnu) |
| Métadonnées, versions, pages, droits d'accès | Feuille de route p.2 | TERMINÉ ET TESTÉ | — | Filtrage par rôle (lecteur/technicien/responsable) et périmètre machines côté serveur | `tests/test_pgvector_rag.py`, `tests/test_api.py` |
| Embeddings open source + PGVector | Activité p.1 §2.2 | TERMINÉ ET TESTÉ | FastAPI interrogeait un Qdrant local **vide** ; Streamlit utilisait PGVector | Recherche unifiée `src/retrieval/hybrid.py` pour API, Streamlit, LangGraph, bot | `tests/test_pgvector_rag.py`, `tests/test_api.py` |
| BGE-M3 + index Qdrant | Feuille de route p.2, L1.3 | TERMINÉ ET TESTÉ | Qdrant vide, BGE-M3 non téléchargé, code ciblant un ancien corpus fictif | BGE-M3 téléchargé (SHA-256 vérifié), servi par Ollama ; 2 292 passages indexés dans Qdrant ; 3e liste RRF (poids 2 réglé sur VAL) ; état visible dans `/health` et la page Système | `reports/QDRANT_BGE_METRICS.md` (+0,078 nDCG@5, IC 95 % [+0,043 ; +0,116]) ; `tests/test_docker.py` |
| Chaîne RAG LangChain + FastAPI + Streamlit | Feuille de route p.2, L1.4-L1.5 | TERMINÉ ET TESTÉ | Citations vides (Qwen3 ne remplissait pas le champ) | Marqueurs `[S#]` analysés, citations vérifiées contre les sources récupérées, page exacte | `tests/test_rag_citations.py`, `tests/test_llm_integration.py` (Qwen3 réel) |
| Réponse fondée, références vérifiables (document + page) | Feuille de route p.2 (critère étape 1) | TERMINÉ ET TESTÉ | — | Démo Grundfos → page 23 | `tests/test_llm_integration.py`, `src.evaluation.run` (rag_e2e) |
| CLIP pour les images + descriptions indexées | Activité p.1 §2.3 | TERMINÉ ET TESTÉ | Grundfos : 0 description sur 17 figures | `scripts/describe_missing_figures.py` (Qwen2.5-VL, ajout seul) | recherche visuelle (évaluation multimodale) |
| VLM à poids ouverts, analyse de photo | Feuille de route p.2, L2.1 | TERMINÉ ET TESTÉ | `photo.py` : `IndexError` sans équipement identifié | Correction + prompt généralisé | `tests/test_llm_integration.py` (Qwen2.5-VL réel) |
| Recherche texte→image, figures | Feuille de route p.2, L2.2 | PARTIELLEMENT IMPLÉMENTÉ | Encodeur CLIP anglais (non multilingue) | Traduction FR→EN avant encodage | évaluation multimodale (figures altérées) |
| Fusion des résultats + reranking | Feuille de route p.2 | TERMINÉ ET TESTÉ | Paramètre `rerank` accepté mais jamais appliqué | RRF (CLIP + plein texte [+ BGE-M3]) puis cross-encoder optionnel sur 20 pages (`RAG_RERANK`) | `src.reranking.evaluate_manuals` (protocole B) |
| 800 à 1 500 exemples vérifiés pour adapter un reranker | Feuille de route p.2, L2.3 | TERMINÉ ET TESTÉ | Jeu existant tiré de l'article Transformers / d'un corpus fictif | `src/reranking/manuals.py` : **1 138 exemples** (3 manuels, questions FR/EN générées par LLM local, vérification automatique, 59 rejets), séparation par page | `data/reranking/manuals/dataset_stats.json` |
| Reranker adapté et versionné ; comparaison sans / initial / adapté (nDCG@5, MRR@10) | Feuille de route p.2, L2.4-L2.5 | PARTIELLEMENT IMPLÉMENTÉ | Aucun modèle adapté entraîné | `maintidoc-reranker-v1` entraîné (manifeste versionné) ; comparaison avec bootstrap apparié. Pipeline réel : l'adapté est **inférieur** à l'initial (−0,028 nDCG@5, significatif) ; l'initial est supérieur à l'absence de reranker (+0,076). Reranking désactivé par défaut (démo Grundfos) | `reports/RERANKER_METRICS.md` |
| Sorties structurées Pydantic (citations, incertitude, clarification) | Feuille de route p.2 | TERMINÉ ET TESTÉ | — | `src/rag/schemas.py` (`MaintiDocAnswer`) | `tests/test_rag_citations.py` |
| Photo → réponse sourcée ou clarification | Feuille de route p.3 (critère étape 2) | TERMINÉ ET TESTÉ | — | — | `tests/test_llm_integration.py` |
| Interface Streamlit : chargement du PDF, questions, réponses | Activité p.1 §2.5 | TERMINÉ ET TESTÉ | Pas de chargement de PDF | Page Documents : dépôt d'un PDF (responsable), extraction LlamaIndex/PyMuPDF, aperçu ; hors corpus actif | `tests/test_streamlit_ui.py` ; extraction réelle |
| RAG agentique LangChain (outils, contexte) | Activité p.1 §2.6 | TERMINÉ ET TESTÉ | Agent impossible à importer (`confirm_ticket` absent) | Outils réécrits (11 outils) ; agent ReAct LangGraph + agent `create_agent` avec middlewares (cours p. 50-70) | `tests/test_agent_react.py`, `tests/test_middleware_agent.py` |
| Middlewares LangChain (erreurs d'outils, prompt dynamique, garde-fous) | Cours p. 55-70 | TERMINÉ ET TESTÉ | Absents | `src/agent/middleware_agent.py` (`wrap_tool_call`, `dynamic_prompt`, `before_model`, `ToolCallLimitMiddleware`) | `tests/test_middleware_agent.py` (5 tests) |
| Graphe d'états et transitions LangGraph | Feuille de route p.3, L3.1 | TERMINÉ ET TESTÉ | `interrupt()` appelé mais non géré par Streamlit | Workflow `understand → (garantie / documents) → history → open_tickets → draft → respond → human_review` | `tests/test_workflow.py` |
| Serveur MCP simulant le service de maintenance | Feuille de route p.3, L3.2 | TERMINÉ ET TESTÉ | Aucun serveur MCP démarré ; outils Python présentés comme MCP | `src/mcp/server.py` : FastMCP, **Streamable HTTP** (port 23000 ; 8003 sur l'hôte) et STDIO | `tests/test_mcp_e2e.py` (client SDK MCP officiel) |
| Outils `get_equipment_history`, `get_open_tickets`, `create_ticket(equipment_id, title, description, approval_token)` | Feuille de route p.3 | TERMINÉ ET TESTÉ | `create_ticket` avec jeton absent du serveur actuel | Outil MCP `create_ticket` : jeton signé émis par la validation humaine, lié au validateur et au contenu exact, usage unique, idempotent → ordre de travail `OT-AAAA-NNNNN` | `tests/test_mcp_e2e.py` (jeton absent, falsifié, autre utilisateur, contenu modifié, rejeu) |
| Client MCP intégré + contrôles d'autorisation côté serveur | Feuille de route p.3, L3.3 | TERMINÉ ET TESTÉ | — | Identité par assertion JWT signée (en-tête), jamais en argument d'outil ; `MultiServerMCPClient` (langchain-mcp-adapters) | `tests/test_mcp_e2e.py` |
| Test avec MCP Inspector | Cours p. 140 | PARTIELLEMENT IMPLÉMENTÉ | — | Procédure documentée (README) ; validation faite avec le client du SDK MCP officiel (même protocole) | `tests/test_mcp_e2e.py` |
| Brouillons de tickets + interruption pour approbation humaine explicite | Feuille de route p.3, L3.4-L3.5 | TERMINÉ ET TESTÉ | Pas d'interruption effective | Nœud `human_review` avec `interrupt()` ; reprise par l'utilisateur qui a lancé le workflow (Streamlit, API `/workflow/{id}/resume`, bot) | `tests/test_workflow.py` |
| Approbation liée au contenu exact et à l'utilisateur ; idempotence | Feuille de route p.3 | TERMINÉ ET TESTÉ | Deux systèmes de tickets incompatibles | `src/maintenance/tickets.py` : BROUILLON → EN ATTENTE → VALIDÉ/REFUSÉ (+ ANNULÉ), empreinte SHA-256, séparation des tâches, journal `ticket_events` | `tests/test_tickets_workflow.py` |
| L'assistant ne crée le ticket qu'après approbation explicite | Feuille de route p.3 (critère étape 3) | TERMINÉ ET TESTÉ | — | L'IA crée un BROUILLON ; seule la validation humaine produit le jeton ; l'ordre de travail exige ce jeton | `tests/test_mcp_e2e.py`, `tests/test_api.py` |
| Bot Telegram (aiogram) relié à FastAPI, commandes /start /ask /analyze /history /tickets /create_ticket /approve /cancel | Feuille de route p.3-4, L4.1 | PARTIELLEMENT IMPLÉMENTÉ | Bot **cassé** (importait `compute_approval_token` inexistant) et contournant l'API | `src/bot/telegram_bot.py` réécrit en client de l'API ; liaison de compte par code à usage unique ; approbation du contenu exact | `tests/test_telegram_bot.py` (8 tests contre l'API réelle) ; **Telegram lui-même non testé** (pas de jeton de bot) |
| Comptes de messagerie liés à des identités autorisées | Feuille de route p.4, L4.2 | TERMINÉ ET TESTÉ | — | `/auth/telegram/link-code` + `/bot/link` ; code généré depuis Streamlit | `tests/test_telegram_bot.py` |
| Docker Compose, dépendances versionnées | Feuille de route p.4, L4.3 | voir §4 | Pas de service MCP ; `.dockerignore` absent (image de 7 Go) ; ports en conflit | `docker-compose.yml` (postgres 5433, mcp 8003, api 8002, streamlit 8502, qdrant) ; `Dockerfile` avec cache pip | `tests/test_docker.py` |
| Tests d'intégration, injection de prompt, contrôle d'accès, approbation | Feuille de route p.4, L4.4 | TERMINÉ ET TESTÉ | Tests anciens orientés corpus fictif | `tests/` (≈ 130 tests) | `pytest` |
| ≈ 150 scénarios, latence, citations, sécurité, ressources | Feuille de route p.4, L4.5 | TERMINÉ ET TESTÉ | `src/evaluation` cassé (imports inexistants) | Réécrit : 150 scénarios réels, 6 catégories ; 96/150 (RAG 15/15, MCP 10/10, validation 10/10, sécurité 10/11 puis INJ-06 corrigé, multimodal 4/5, retrieval page exacte 47/99) | `reports/EVALUATION_REPORT.md` |
| Documentation utilisateur et technique | Feuille de route p.4, L4.6 | TERMINÉ ET TESTÉ | README décrivant une architecture obsolète | README, ce rapport, `FINALIZATION_REPORT.md` | relecture |
| Citations vérifiables, filtrage selon les autorisations | Feuille de route p.5 | TERMINÉ ET TESTÉ | — | — | `tests/test_rag_citations.py` |
| Pas de pilotage de machines | Feuille de route p.1 et p.5 | TERMINÉ ET TESTÉ | — | Aucun outil d'action machine ; tickets = demandes d'intervention | revue des outils (`tests/test_agent_react.py`) |
| Secrets protégés, entrées non fiables, limites d'appels, journalisation | Feuille de route p.5 | TERMINÉ ET TESTÉ | — | Secrets dans `.env` (ignoré), assainissement anti-injection, limite API 429, `MAX_TOOL_CALLS`, journal `access_logs` | `tests/test_api.py`, `tests/test_workflow.py` |
| Scénario SAV : catégories « Documentation et photo » / « Garantie », outil local `consulter_garantie` | Support absent (consigne transmise par le porteur) | PARTIELLEMENT IMPLÉMENTÉ | Absent | Catégorie détectée dans `understand` ; « Garantie » → outil LOCAL `src/maintenance/warranty.py` (sans MCP ni LLM, données fictives) ; « Documentation et photo » → RAG multimodal | `tests/test_workflow.py` (3 tests) |
| n8n comme client MCP | Cours p. 142, 146 | NON IMPLÉMENTÉ | — | Optionnel dans le cours ; le serveur Streamable HTTP est compatible (URL + en-tête d'identité) | — |
| PostgresSaver (checkpointer persistant) | Cours p. 26 | NON IMPLÉMENTÉ | — | `InMemorySaver` (les tickets et conversations sont, eux, persistés dans PostgreSQL) | — |

## 4. Mesures (résultats observés le 20/12/2026)

| Mesure | Résultat | Source |
|---|---|---|
| Évaluation sur 150 scénarios | 96/150 : RAG 15/15, MCP 10/10, validation 10/10, sécurité 10/11 (INJ-06 corrigé ensuite), multimodal 4/5, page exacte 47/99 | `reports/EVALUATION_REPORT.md` |
| BGE-M3/Qdrant contre sans Qdrant (TEST, 100 requêtes) | nDCG@5 0,378 → 0,456 ; Recall@5 0,46 → 0,61 ; significatif | `reports/QDRANT_BGE_METRICS.md` |
| Reranker initial contre sans reranker (pipeline) | +0,076 nDCG@5, significatif | `reports/RERANKER_METRICS.md` |
| Reranker adapté contre initial (pipeline) | −0,028 nDCG@5, significatif : **pas d'amélioration** ; reranking désactivé par défaut | `reports/RERANKER_METRICS.md` |
| Démos imposées (Qwen3 réel) | Grundfos p. 23 ; Atlas et SKF fondées sur le bon manuel | `tests/test_llm_integration.py` |
