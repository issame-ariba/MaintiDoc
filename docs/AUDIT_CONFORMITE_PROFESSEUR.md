# Audit de conformité aux supports du professeur — MaintiDoc

Date de l'audit : 19-20 décembre 2026 · Branche `feature/security-auth`

## 1. Supports examinés

| Support demandé | Présent dans `docs/` | Lu |
|---|---|---|
| Feuille de route du projet IA Générative Multi Modale et Agentique (Pr. M. Youssfi, 5 p.) | oui (`Feuille de route … .pdf` + `.txt`) | oui, intégralement |
| RAG Multi Modal Agentique (Activité — Partie I, 3 p.) | oui (`Activite_RAG_Multimodal_Agentique.pdf` + `.txt`) | oui, intégralement |
| Projet IA Générative Multi-Modale (support de cours, 154 p.) | oui (`Projet  IA Générative Multi-Modale.pdf` + `.txt`) | oui, par recherche ciblée : LangChain `create_agent` et middlewares (p. 50-70), LangGraph et checkpointers, MCP (FastMCP, Streamable HTTP, MCP Inspector, client `MultiServerMCPClient`, p. 135-145), n8n |
| Support Résumé Agentic AI et MCP — Pr. YOUSSFI | **absent** | **non vérifiable** |
| Part 2 — IA Générative Multi-Modale — Modèles génératifs V4 | **absent** | **non vérifiable** |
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
- **Reranker : `mmarco-mMiniLMv2` multilingue**, celui prévu à l'origine. Il est utilisé par défaut depuis le 21/12, après
  mesure sur la partie validation (`reports/RETRIEVAL_V2.md`). Le modèle anglais initial et le modèle adapté aux manuels,
  comparés dans `reports/RERANKER_METRICS.md`, restent sélectionnables (`RAG_RERANK=base|adapted`).

## 3. Tableau de conformité

Légende : **Conforme et testé** · **Partiellement conforme** · **Non implémenté** · **Non vérifiable**

| Exigence | Source et page | État actuel | Problème (constaté à l'audit) | Correction effectuée | Test |
|---|---|---|---|---|---|
| Document technique de maintenance (texte, images, tableaux) | Activité p.1 §2.1 | Conforme et testé | Corpus initial = article Transformers | 3 manuels constructeurs, manifeste SHA-256, ancien PDF archivé | `tests/test_corpus_manifest.py` |
| Extraction LlamaIndex (texte, images, tableaux) | Activité p.1 §2.2 | Conforme et testé | Texte rangé par numéro de page **imprimé** → pages SKF décalées (0 % exactes) | `extract_pdf.py` corrigé ; `scripts/fix_page_numbers.py` (5 699 fragments réalignés, 99,6 % exacts, sans recalcul d'embeddings) | `tests/test_pgvector_rag.py` (pages), extraction réelle d'un PDF déposé (36 p., 17 images, 43 tableaux) |
| PyMuPDF + OCR local si nécessaire | Feuille de route p.2 (étape 1) | Conforme et testé | OCR (RapidOCR ONNX local, repli Tesseract puis Qwen2.5-VL) en échec sous Windows : `NamedTemporaryFile` encore ouvert pendant `pix.save()` | `extract_pdf.py` : fichier temporaire créé par `mkstemp`, descripteur fermé avant écriture, suppression garantie | `tests/test_ocr_extraction.py` (page scannée sans couche texte → texte reconnu) |
| Métadonnées, versions, pages, droits d'accès | Feuille de route p.2 | Conforme et testé | — | Filtrage par rôle (lecteur/technicien/responsable) et périmètre machines côté serveur | `tests/test_pgvector_rag.py`, `tests/test_api.py` |
| Embeddings open source + PGVector | Activité p.1 §2.2 | Conforme et testé | FastAPI interrogeait un Qdrant local **vide** ; Streamlit utilisait PGVector | Recherche unifiée `src/retrieval/hybrid.py` pour API, Streamlit, LangGraph, bot | `tests/test_pgvector_rag.py`, `tests/test_api.py` |
| BGE-M3 + index Qdrant | Feuille de route p.2, L1.3 | Conforme et testé | Qdrant vide, BGE-M3 non téléchargé, code ciblant un ancien corpus fictif | BGE-M3 téléchargé (SHA-256 vérifié), servi par Ollama ; 2 292 passages indexés dans Qdrant ; 3e liste RRF (poids 2 réglé sur VAL) ; état visible dans `/health` et la page Système | `reports/QDRANT_BGE_METRICS.md` (+0,078 nDCG@5, IC 95 % [+0,043 ; +0,116]) ; `tests/test_docker.py` |
| Chaîne RAG LangChain + FastAPI + Streamlit | Feuille de route p.2, L1.4-L1.5 | Conforme et testé | Citations vides (Qwen3 ne remplissait pas le champ) | Marqueurs `[S#]` analysés, citations vérifiées contre les sources récupérées, page exacte | `tests/test_rag_citations.py`, `tests/test_llm_integration.py` (Qwen3 réel) |
| Réponse fondée, références vérifiables (document + page) | Feuille de route p.2 (critère étape 1) | Conforme et testé | — | Démo Grundfos → page 23 | `tests/test_llm_integration.py`, `src.evaluation.run` (rag_e2e) |
| CLIP pour les images + descriptions indexées | Activité p.1 §2.3 | Conforme et testé | Grundfos : 0 description sur 17 figures | `scripts/describe_missing_figures.py` (Qwen2.5-VL, ajout seul) | recherche visuelle (évaluation multimodale) |
| VLM à poids ouverts, analyse de photo | Feuille de route p.2, L2.1 | Conforme et testé | `photo.py` : `IndexError` sans équipement identifié | Correction + prompt généralisé | `tests/test_llm_integration.py` (Qwen2.5-VL réel) |
| Recherche texte→image, figures | Feuille de route p.2, L2.2 | Partiellement conforme | Encodeur CLIP anglais (non multilingue) | Traduction FR→EN avant encodage | évaluation multimodale (figures altérées) |
| Fusion des résultats + reranking | Feuille de route p.2 | Conforme et testé | Paramètre `rerank` accepté mais jamais appliqué | RRF (CLIP + plein texte [+ BGE-M3]) puis cross-encoder optionnel sur 20 pages (`RAG_RERANK`) | `src.reranking.evaluate_manuals` (protocole B) |
| 800 à 1 500 exemples vérifiés pour adapter un reranker | Feuille de route p.2, L2.3 | Conforme et testé | Jeu existant tiré de l'article Transformers / d'un corpus fictif | `src/reranking/manuals.py` : **1 138 exemples** (3 manuels, questions FR/EN générées par LLM local, vérification automatique, 59 rejets), séparation par page | `data/reranking/manuals/dataset_stats.json` |
| Reranker adapté et versionné ; comparaison sans / initial / adapté (nDCG@5, MRR@10) | Feuille de route p.2, L2.4-L2.5 | Partiellement conforme | Aucun modèle adapté entraîné | `maintidoc-reranker-v1` entraîné (manifeste versionné) ; comparaison avec bootstrap apparié. Pipeline réel : l'adapté est **inférieur** à l'initial (−0,028 nDCG@5, significatif) ; l'initial est supérieur à l'absence de reranker (+0,076). Reranking désactivé par défaut (démo Grundfos) | `reports/RERANKER_METRICS.md` |
| Sorties structurées Pydantic (citations, incertitude, clarification) | Feuille de route p.2 | Conforme et testé | — | `src/rag/schemas.py` (`MaintiDocAnswer`) | `tests/test_rag_citations.py` |
| Photo → réponse sourcée ou clarification | Feuille de route p.3 (critère étape 2) | Conforme et testé | — | — | `tests/test_llm_integration.py` |
| Interface Streamlit : chargement du PDF, questions, réponses | Activité p.1 §2.5 | Conforme et testé | Pas de chargement de PDF | Page Documents : dépôt d'un PDF (responsable), extraction LlamaIndex/PyMuPDF, aperçu ; hors corpus actif | `tests/test_streamlit_ui.py` ; extraction réelle |
| RAG agentique LangChain (outils, contexte) | Activité p.1 §2.6 | Conforme et testé | Agent impossible à importer (`confirm_ticket` absent) | Outils réécrits (11 outils) ; agent ReAct LangGraph + agent `create_agent` avec middlewares (cours p. 50-70) | `tests/test_agent_react.py`, `tests/test_middleware_agent.py` |
| Middlewares LangChain (erreurs d'outils, prompt dynamique, garde-fous) | Cours p. 55-70 | Conforme et testé | Absents | `src/agent/middleware_agent.py` (`wrap_tool_call`, `dynamic_prompt`, `before_model`, `ToolCallLimitMiddleware`) | `tests/test_middleware_agent.py` (5 tests) |
| Graphe d'états et transitions LangGraph | Feuille de route p.3, L3.1 | Conforme et testé | `interrupt()` appelé mais non géré par Streamlit | Workflow `understand → (garantie / documents) → history → open_tickets → draft → respond → human_review` | `tests/test_workflow.py` |
| Serveur MCP simulant le service de maintenance | Feuille de route p.3, L3.2 | Conforme et testé | Aucun serveur MCP démarré ; outils Python présentés comme MCP | `src/mcp/server.py` : FastMCP, **Streamable HTTP** (port 23000 ; 8003 sur l'hôte) et STDIO | `tests/test_mcp_e2e.py` (client SDK MCP officiel) |
| Outils `get_equipment_history`, `get_open_tickets`, `create_ticket(equipment_id, title, description, approval_token)` | Feuille de route p.3 | Conforme et testé | `create_ticket` avec jeton absent du serveur actuel | Outil MCP `create_ticket` : jeton signé émis par la validation humaine, lié au validateur et au contenu exact, usage unique, idempotent → ordre de travail `OT-AAAA-NNNNN` | `tests/test_mcp_e2e.py` (jeton absent, falsifié, autre utilisateur, contenu modifié, rejeu) |
| Client MCP intégré + contrôles d'autorisation côté serveur | Feuille de route p.3, L3.3 | Conforme et testé | — | Identité par assertion JWT signée (en-tête), jamais en argument d'outil ; `MultiServerMCPClient` (langchain-mcp-adapters) | `tests/test_mcp_e2e.py` |
| Test avec MCP Inspector | Cours p. 140 | Partiellement conforme | — | Procédure documentée (README) ; validation faite avec le client du SDK MCP officiel (même protocole) | `tests/test_mcp_e2e.py` |
| Brouillons de tickets + interruption pour approbation humaine explicite | Feuille de route p.3, L3.4-L3.5 | Conforme et testé | Pas d'interruption effective | Nœud `human_review` avec `interrupt()` ; reprise par l'utilisateur qui a lancé le workflow (Streamlit, API `/workflow/{id}/resume`, bot) | `tests/test_workflow.py` |
| Approbation liée au contenu exact et à l'utilisateur ; idempotence | Feuille de route p.3 | Conforme et testé | Deux systèmes de tickets incompatibles | `src/maintenance/tickets.py` : BROUILLON → EN ATTENTE → VALIDÉ/REFUSÉ (+ ANNULÉ), empreinte SHA-256, séparation des tâches, journal `ticket_events` | `tests/test_tickets_workflow.py` |
| L'assistant ne crée le ticket qu'après approbation explicite | Feuille de route p.3 (critère étape 3) | Conforme et testé | — | L'IA crée un BROUILLON ; seule la validation humaine produit le jeton ; l'ordre de travail exige ce jeton | `tests/test_mcp_e2e.py`, `tests/test_api.py` |
| Bot Telegram (aiogram) relié à FastAPI, commandes /start /ask /analyze /history /tickets /create_ticket /approve /cancel | Feuille de route p.3-4, L4.1 | Partiellement conforme | Bot **cassé** (importait `compute_approval_token` inexistant) et contournant l'API | `src/bot/telegram_bot.py` réécrit en client de l'API ; liaison de compte par code à usage unique ; approbation du contenu exact ; mode test `--console` | `tests/test_telegram_bot.py` (14 tests : API réelle, répartiteur aiogram, mode test sans jeton) ; **Telegram lui-même non testé** (pas de jeton de bot). **Écart choisi par le porteur (29/12)** : le service démarré par Docker est un bot **WhatsApp** (`src/bot/whatsapp_bot.py`, même logique de commandes, `tests/test_whatsapp_bot.py`, 15 tests, `docs/WHATSAPP.md`) ; WhatsApp ne fait pas partie des options de la feuille de route (Telegram ou Discord). Le bot Telegram reste dans le code, testé, lançable à la main |
| Comptes de messagerie liés à des identités autorisées | Feuille de route p.4, L4.2 | Conforme et testé | — | `/auth/telegram/link-code` + `/bot/link` ; code généré depuis Streamlit | `tests/test_telegram_bot.py` |
| Docker Compose, dépendances versionnées | Feuille de route p.4, L4.3 | Conforme et testé | Pas de service MCP ; `.dockerignore` absent (image de 7 Go) ; ports en conflit | `docker-compose.yml` (postgres 5433, mcp 8003, api 8002, streamlit 8502, qdrant) ; `Dockerfile` avec cache pip | `tests/test_docker.py` (5/5), `/health` |
| Guide d'installation | Feuille de route p.4, L4.3 | Conforme et testé | README sans installation de l'environnement Python ; manifeste des PDF non versionné | Section « Installation de l'environnement Python » du README ; `data/pdf/metadata/documents_manifest.json` (URL source + SHA-256 des 3 PDF) versionné ; `scripts/download_manuals.py` (téléchargement depuis les URL officielles + contrôle SHA-256) | relecture ; `tests/test_corpus_manifest.py` ; téléchargement réel des 3 PDF dans un dossier vide, empreintes conformes |
| Versionner dépendances, prompts et modèles | Feuille de route p.4 (étape 4) | Partiellement conforme | Aucune version figée | `requirements-lock.txt` (pip freeze de l'image Docker, 265 paquets) ; prompts dans le code source (`src/rag/chain.py`, `src/agent/graph.py`, …) donc versionnés par git ; modèles désignés par nom/étiquette (`qwen3:14b`, `qwen2.5vl:3b`, `bge-m3`, CLIP ViT-B-32 laion2b_s34b_b79k) ; reranker adapté décrit par `maintidoc_manifest.json`. Les **poids** des modèles ne sont pas dans git (taille, licences) : ils se reconstruisent (`python -m src.reranking.train`) ou se téléchargent | relecture |
| Note de cadrage et architecture | Feuille de route p.2, L1.1 | Conforme et testé | Note d'architecture obsolète (ancien corpus) | `docs/ARCHITECTURE.md` réécrit (diagrammes, pipeline, workflow, sécurité, déploiement) | relecture contre le code |
| Rapport de tests documentaires et d'accès | Feuille de route p.2, L1.6 | Conforme et testé | Absent | `scripts/verify_journeys.py` → `reports/ACCESS_JOURNEYS.md` (25 contrôles par rôle lecteur / technicien / responsable contre l'API réelle) ; catégorie retrieval de l'évaluation | 25/25 ; `reports/EVALUATION_REPORT.md` |
| Application V2 texte + photographie | Feuille de route p.3, L2.6 | Conforme et testé | — | Page Streamlit « Assistant IA » (photo jointe) et `/analyze` (Qwen2.5-VL + CLIP + RAG) | `tests/test_llm_integration.py` ; `/analyze` dans Docker (Grundfos p. 28 et 30) |
| Démonstration de bout en bout (étape 3) | Feuille de route p.3, L3.6 | Conforme et testé | — | Parcours question → historique MCP → brouillon → validation humaine → ordre de travail `OT-AAAA-NNNNN` | `reports/ACCESS_JOURNEYS.md`, `tests/test_mcp_e2e.py` |
| Démonstration et soutenance finale | Feuille de route p.4, L4.7 | Non vérifiable | — | Relève du porteur de projet ; vidéo `docs/demo_maintidoc.mp4` présente, scénario de démonstration dans le README | — |
| Critère étape 4 : depuis Telegram, photo → réponse sourcée, historique, approbation, refus des actions non autorisées | Feuille de route p.4 | Partiellement conforme | — | Toutes les commandes passent par l'API (testées) ; la réception de photo et l'échange via les serveurs Telegram ne sont **pas testés en réel** (pas de jeton de bot). Même chose pour WhatsApp : commandes et photos testées contre l'API réelle avec un faux serveur Meta, pas avec les serveurs de Meta (compte et adresse HTTPS requis) | `tests/test_telegram_bot.py`, `tests/test_whatsapp_bot.py` |
| Tests d'intégration, injection de prompt, contrôle d'accès, approbation | Feuille de route p.4, L4.4 | Conforme et testé | Tests anciens orientés corpus fictif | `tests/` (≈ 150 tests) | `pytest` |
| ≈ 150 scénarios, latence, citations, sécurité, ressources | Feuille de route p.4, L4.5 | Conforme et testé | `src/evaluation` cassé (imports inexistants) | Réécrit : 150 scénarios réels, 6 catégories. Dernier passage (configuration finale avec Qdrant) : **110/150** — RAG 15/15, MCP 10/10, validation 10/10, sécurité 11/11 (INJ-06 compris ; catégorie rejouée seule après correction d'un compteur faussé par des tests concurrents), multimodal 4/5, retrieval page exacte 60/99 (Recall@5 0,61). Passage précédent sans Qdrant : 96/150 | `reports/EVALUATION_REPORT.md` |
| Documentation utilisateur et technique | Feuille de route p.4, L4.6 | Conforme et testé | README décrivant une architecture obsolète | README, ce rapport, `FINALIZATION_REPORT.md` | relecture |
| Citations vérifiables, filtrage selon les autorisations | Feuille de route p.5 | Conforme et testé | — | — | `tests/test_rag_citations.py` |
| Pas de pilotage de machines | Feuille de route p.1 et p.5 | Conforme et testé | — | Aucun outil d'action machine ; tickets = demandes d'intervention | revue des outils (`tests/test_agent_react.py`) |
| Secrets protégés, entrées non fiables, limites d'appels, journalisation | Feuille de route p.5 | Conforme et testé | — | Secrets dans `.env` (ignoré), assainissement anti-injection, limite API 429, `MAX_TOOL_CALLS`, journal `access_logs` | `tests/test_api.py`, `tests/test_workflow.py` |
| Scénario SAV : catégories « Documentation et photo » / « Garantie », outil local `consulter_garantie` | Support absent (consigne transmise par le porteur) | Partiellement conforme | Absent | Catégorie détectée dans `understand` ; « Garantie » → outil LOCAL `src/maintenance/warranty.py` (sans MCP ni LLM, données fictives) ; « Documentation et photo » → RAG multimodal | `tests/test_workflow.py` (3 tests) |
| n8n | Cours p. 142, 146 | Partiellement conforme | Absent | Intégration par webhooks signés : événements de tickets sortants, alertes entrantes en BROUILLON (`src/integrations/n8n.py`, `integrations/n8n/`). n8n comme client MCP : non testé | `tests/test_n8n.py` (12 tests) ; essai réel avec n8n 3.6.8 (`docs/N8N.md`) |
| PostgresSaver (checkpointer persistant) | Cours p. 26 | Conforme et testé | `InMemorySaver` | `src/agent/checkpoint.py` : une décision en attente survit au redémarrage de l'API ; fil effacé une fois terminé | `tests/test_workflow.py` |

## 4. Mesures (résultats observés, mis à jour le 29/12/2026)

| Mesure | Résultat | Source |
|---|---|---|
| Évaluation sur 150 scénarios | **136/150** le 29/12 (code final) : RAG 15/15, MCP 10/10, validation 10/10, sécurité 11/11, multimodal 5/5, page exacte 85/99, MRR@10 0,711 (départ : 110/150, page exacte 60/99) |
| BGE-M3/Qdrant contre sans Qdrant (TEST, 100 requêtes) | nDCG@5 0,378 → 0,456 ; Recall@5 0,46 → 0,61 ; significatif | `reports/QDRANT_BGE_METRICS.md` |
| Reranker initial contre sans reranker (pipeline) | +0,076 nDCG@5, significatif | `reports/RERANKER_METRICS.md` |
| Reranker adapté contre initial (pipeline) | −0,028 nDCG@5, significatif : **pas d'amélioration** ; non utilisé. Par défaut : reranker multilingue mMiniLM (`RAG_RERANK=multi`, `reports/RETRIEVAL_V2.md`) | `reports/RERANKER_METRICS.md` |
| Installation neuve depuis un clone de `publish/clean` | téléchargement + SHA-256, indexation complète, image Docker, `/health` ok, pytest 135, `-m llm` 7/7, parcours 25/25, 3 démos aux mêmes pages | `FINALIZATION_REPORT.md` §9 |
| Tests automatisés | 29/12 : pytest 177 réussis (suite par défaut) ; `-m docker` 5/5 ; `-m llm` 28/28 ; parcours par rôle 25/25 ; audit des pages : 0 page fausse | `pytest`, `reports/ACCESS_JOURNEYS.md`, `FINALIZATION_REPORT.md` §10 |
| Démos imposées (Qwen3 réel) | Grundfos p. 23 ; Atlas Copco p. 77 ; SKF p. 72 ; photo Grundfos → p. 23 (API Docker, 29/12) | `tests/test_llm_integration.py` |
| Questions hors sujet (Qwen3 réel, hors des 150 scénarios) | refus à tort 1/211 questions de maintenance ; hors sujet écartées par le contrôle 60/61 (la 61e est refusée par Qwen3) | `reports/RETRIEVAL_V2.md` |
