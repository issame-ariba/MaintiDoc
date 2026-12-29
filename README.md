# MaintiDoc

Assistant intelligent de maintenance industrielle : RAG multimodal agentique sur trois manuels
constructeurs, historique des interventions via MCP et tickets soumis à validation humaine.

MaintiDoc ne pilote aucun équipement. L'IA propose ; un responsable humain décide.

## 1. Architecture

```
   ┌──── Streamlit :8502 ────┐   ┌──── FastAPI :8002 (/docs) ────┐   ┌──── Bot WhatsApp ────┐
   │ Assistant · Recherche · │   │ /ask /analyze /search /tickets │◀──│ client HTTP de l'API │
   │ Tickets · Historique …  │   │ /workflow/{id}/resume /health  │   │ (webhook Meta :8004) │
   └────────────┬────────────┘   └───────────────┬───────────────┘   └──────────────────────┘
                │          mêmes modules Python (src/)                │
   ┌────────────▼──────────────────────────────────────────────────────▼───────────────────────────┐
   │ LangGraph : workflow understand → [Garantie : outil local | Documentation et photo : RAG] →   │
   │ history (MCP) → open_tickets (MCP) → draft → respond → human_review (interrupt)               │
   │ Agents : ReAct LangGraph · LangChain create_agent + middlewares (12 outils)                   │
   └──────┬──────────────────────────────┬──────────────────────────────┬──────────────────────────┘
          │ RAG hybride + reranking      │ LLM / VLM / embeddings       │ maintenance
   ┌──────▼─────────────────────┐ ┌──────▼──────────────────────┐ ┌─────▼──────────────────────────┐
   │ PostgreSQL 17 + pgvector   │ │ Ollama (hôte Windows)        │ │ Serveur MCP :8003/mcp          │
   │ 21 679 éléments CLIP 512 d │ │ qwen3:14b · qwen2.5vl:3b ·   │ │ FastMCP, Streamable HTTP       │
   │ + plein texte PostgreSQL   │ │ bge-m3                       │ │ identité signée (JWT HMAC),    │
   │ Qdrant : passages BGE-M3   │ │ host.docker.internal:11434   │ │ create_ticket + jeton d'appro. │
   └────────────────────────────┘ └──────────────────────────────┘ └────────────────────────────────┘
```

| Brique | Rôle | Fichiers |
|---|---|---|
| PGVector | Base multimodale principale (texte, tableaux, images, descriptions) commune à tous les clients | `src/vectorstore/stores.py`, `src/retrieval/hybrid.py` |
| Qdrant + BGE-M3 | 2 256 passages de page encodés par BGE-M3 (Ollama, 1 024 dim.), liste principale de la fusion (question d'origine) | `src/vectorstore/qdrant_bge.py` |
| Reranker | Par défaut mmarco-mMiniLMv2 (multilingue, 470 Mo téléchargés au premier usage). Modèle anglais initial et modèle adapté aux manuels conservés pour comparaison (`reports/RERANKER_METRICS.md`) | `src/reranking/` |
| CLIP ViT-B-32 | Embeddings texte/image (512 d), recherche visuelle | `src/embeddings/clip_embedder.py` |
| Qwen3:14b | Réponses sourcées, réécriture de requête, agent ReAct, proposition de ticket | `src/rag/chain.py`, `src/agent/` |
| Qwen2.5-VL:3b | Description des figures et des photos d'équipement | `src/multimodal/image_describer.py`, `src/rag/photo.py` |
| LangGraph / LangChain | Workflow partagé (avec `interrupt`), agent ReAct, agent `create_agent` à middlewares | `src/agent/` |
| MCP | Historique, recherche d'interventions, tickets ouverts, brouillons, `create_ticket` (jeton), enregistrement | `src/mcp/server.py`, `src/mcp/client.py` |
| Tickets | BROUILLON → EN ATTENTE DE VALIDATION → VALIDÉ / REFUSÉ (+ ANNULÉ) → ordre de travail | `src/maintenance/tickets.py`, `src/maintenance/approval.py` |
| Garantie (SAV) | Outil LOCAL `consulter_garantie` (catégorie « Garantie », données fictives) | `src/maintenance/warranty.py` |
| Bot WhatsApp | Client de l'API (WhatsApp Cloud API de Meta, webhook signé) ; liaison du numéro par code à usage unique ; mode test sans compte Meta. Le bot Telegram reste disponible | `src/bot/whatsapp_bot.py`, `src/bot/telegram_bot.py` |
| n8n | Webhooks signés : événements de tickets sortants, alertes entrantes en BROUILLON | `src/integrations/n8n.py`, `integrations/n8n/` |

### Recherche hybride

1. Traduction de la question en mots-clés anglais : glossaire de maintenance, puis Qwen3. Le corpus est en anglais.
2. Routage : un fabricant nommé ou un équipement (`PMP-`, `CMP-`, `BRG-`) limite la recherche à son manuel. Le simple
   vocabulaire (« vis », « roue », « graisse ») ne donne qu'un léger bonus, car ces mots existent dans les trois manuels.
3. Quatre listes : BGE-M3 sur les passages de page (Qdrant, question d'origine), BM25 sur les mêmes passages, plein texte
   pondéré par IDF sur les fragments (texte, tableaux, descriptions de figures) et CLIP dense.
4. Fusion RRF au niveau de la **page**, puis reranking multilingue des 10 premières pages (`RAG_RERANK=multi|none|base|adapted`).
   Une page dont le titre de section répond à la question garde toujours une place. Mesures : `reports/RETRIEVAL_V2.md`.
5. Question hors sujet (score faible, aucun fabricant ni équipement nommé) : Qwen3 la classe d'abord, et une question
   générale est refusée sans citation (`reports/RETRIEVAL_V2.md`).
6. Qwen3 répond en JSON structuré avec des marqueurs `[S1]`. Le code ne garde que les citations qui
   correspondent à des sources réellement récupérées : document, version, **page PDF exacte** et extrait.

### Workflow de ticket (validation humaine)

```
BROUILLON ──soumettre──▶ EN ATTENTE DE VALIDATION ──valider──▶ VALIDÉ ──MCP create_ticket──▶ ordre de travail OT-…
 │  ▲                                 └──refuser (motif)──▶ REFUSÉ ──reprendre──┘   (jeton d'approbation signé)
 └──annuler──▶ ANNULÉ
```

- Une proposition de l'agent met le workflow LangGraph en pause (`interrupt`). L'auteur choisit alors de
  soumettre, d'annuler ou de garder en brouillon, depuis Streamlit, l'API ou WhatsApp.

- Préparer, modifier ou soumettre : technicien (dans son périmètre machines) ou responsable.
- Valider ou refuser : **responsable uniquement**, par une action humaine. Aucun outil LLM ni MCP ne valide.
  Les canaux `agent` et `mcp` sont refusés.
- Séparation des tâches : un responsable ne décide pas d'un ticket qu'il a créé.
- La décision porte sur le contenu affiché (empreinte SHA-256). Chaque transition est journalisée (`ticket_events`).
- La validation émet un **jeton d'approbation** signé. Il est lié au validateur et au contenu exact, expire
  après 15 min et ne sert qu'une fois. Le backend le transmet à l'outil MCP `create_ticket`, qui crée l'ordre
  de travail. Rejouer le même jeton ne crée pas de doublon. Le jeton n'est jamais renvoyé au client ni montré
  au LLM.
- Un ticket contient : équipement, description, symptômes, diagnostic proposé, cause possible,
  action recommandée, sources documentaires, date et statut.

## 2. Corpus actif (3 documents)

| Fabricant | Document | Pages | Fragments |
|---|---|---:|---:|
| Grundfos | CR, CRI, CRN, CRT Installation and Operating Instructions (02.2023) | 36 | 733 |
| Atlas Copco | Compressed Air Manual, 9th edition | 148 | 2 239 |
| SKF | SKF Bearing Maintenance Handbook (2011) | 454 | 18 707 |

Le manifeste est `data/pdf/metadata/documents_manifest.json` (SHA-256 vérifiés). Le PDF
« Attention is all you need » est archivé dans `data/pdf/archive/` et exclu de la recherche.
Les numéros de page cités sont les numéros **physiques du PDF**, ceux qu'affiche une visionneuse.

## 3. Lancement (Docker)

### Installation sur un nouvel ordinateur (procédure testée depuis un clone neuf)

Prérequis : Windows avec Docker Desktop, Python 3.12, Ollama ; GPU recommandé pour Qwen3:14b (8 Go de VRAM utilisés ici).
Les PDF, les fichiers extraits et les bases ne sont pas dans le dépôt : ils sont reconstruits par les étapes suivantes.
Ces étapes ont été exécutées telles quelles sur un clone neuf de la branche (base et Qdrant vides).

```powershell
# 1. Environnement Python
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-extra.txt

# 2. Configuration : copier puis définir au minimum DB_PASSWORD et MAINTIDOC_SECRET_KEY (valeurs fortes, jamais committées)
copy .env.example .env

# 3. Modèles locaux (Ollama sur l'hôte, pas dans Docker)
ollama pull qwen3:14b
ollama pull qwen2.5vl:3b
ollama pull bge-m3

# 4. Les 3 manuels, depuis leurs URL officielles, avec contrôle SHA-256
.venv\Scripts\python -m scripts.download_manuals

# 5. Bases de données
docker compose up -d postgres qdrant

# 6. Extraction + indexation (mesuré : Grundfos 1,5 min, Atlas Copco 8 min, SKF 23 min ; Qdrant 2,5 min)
.venv\Scripts\python -m src.indexing.indexer --no-descriptions     # sans --no-descriptions : + descriptions Qwen2.5-VL (bien plus long)
.venv\Scripts\python -m src.vectorstore.qdrant_bge index

# 7. Application : construire l'image, démarrer, puis copier les fichiers extraits dans le volume partagé
docker compose up -d --build mcp api streamlit
docker compose cp data/. api:/app/data/
docker compose restart mcp api streamlit

# 8. Comptes de démonstration (mots de passe générés dans data\.secrets\demo_accounts.txt, non versionné)
.venv\Scripts\python -m scripts.create_demo_users
```

Contrôles : http://localhost:8002/health (tous les contrôles `ok`), http://localhost:8502, puis
`.venv\Scripts\python -m pytest` et `.venv\Scripts\python -m scripts.verify_journeys`.

### Relancer une installation existante

Prérequis : Docker Desktop et Ollama sur Windows, avec les deux modèles installés.

```powershell
ollama pull qwen3:14b
ollama pull qwen2.5vl:3b
```

Ne lancez pas de second Ollama dans Docker. N'utilisez jamais `docker compose down -v`, qui
supprimerait les volumes.

```powershell
cd <dossier du projet>\MaintiDoc
docker compose up -d --build postgres qdrant mcp api streamlit
docker compose ps
```

Si le réseau est trop lent pour retélécharger torch, vous pouvez construire une image incrémentale à partir d'une
image MaintiDoc existante. Elle ajoute seulement les dépendances manquantes et le code courant :

```powershell
docker build -f docker/Dockerfile.incremental -t maintidoc-app:latest .
docker compose up -d postgres qdrant mcp api streamlit
```

Les modèles Hugging Face (CLIP) sont mis en cache dans le volume (`HF_HOME=/app/data/.cache/huggingface`).
Ils sont téléchargés au premier appel. Vous pouvez aussi les copier depuis le cache de l'hôte, avec
`docker cp`, vers `/app/data/.cache/huggingface/hub/`.

| Service | Adresse |
|---|---|
| Streamlit | http://localhost:8502 |
| FastAPI | http://localhost:8002 — Swagger : http://localhost:8002/docs |
| MCP (Streamable HTTP) | http://localhost:8003/mcp |
| PostgreSQL + pgvector | localhost:5433 (le port 5432 reste au PostgreSQL natif Windows) |
| Qdrant | http://localhost:6333 |

Index Qdrant + BGE-M3, à construire une fois (2 292 passages, environ 3 minutes sur GPU ; déjà construit dans le volume Qdrant) :

```powershell
ollama pull bge-m3
.venv\Scripts\python -m src.vectorstore.qdrant_bge index
```

Pour créer les comptes de démonstration (idempotent, mots de passe dans `data/.secrets/demo_accounts.txt`) :

```powershell
.venv\Scripts\python -m scripts.create_demo_users
```

| Compte | Rôle |
|---|---|
| technicien.demo@maintidoc.local | technicien (PMP-101, CMP-204, BRG-301) |
| responsable.demo@maintidoc.local | responsable (validation) |
| lecteur.demo@maintidoc.local | lecteur (documentation seule) |

### Installation de l'environnement Python (tests, scripts, lancement local)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-extra.txt
copy .env.example .env      # puis renseigner DB_PASSWORD, MAINTIDOC_SECRET_KEY, JWT_SECRET_KEY, BOT_SERVICE_TOKEN
```

`requirements-lock.txt` fige les versions exactes de l'image Docker validée (reproduction à l'identique).
Les PDF des manuels ne sont pas versionnés (droits d'auteur). Leurs URL officielles et leurs empreintes SHA-256 sont dans
`data/pdf/metadata/documents_manifest.json`. Pour les récupérer et les vérifier :

```powershell
.venv\Scripts\python -m scripts.download_manuals      # télécharge les 3 PDF manquants, refuse toute empreinte différente
```

### Lancement local (sans conteneurs applicatifs)

Le fichier `.env` doit contenir `DB_HOST=127.0.0.1`, `DB_PORT=5433` et `OLLAMA_BASE_URL=http://127.0.0.1:11434`.
Consultez `.env.example`.

```powershell
.venv\Scripts\python -m src.mcp.server                  # MCP sur :23000 (MCP_URL=http://127.0.0.1:23000/mcp)
.venv\Scripts\uvicorn src.api.app:app --port 8010
.venv\Scripts\streamlit run app.py --server.port 8510
```

## 4. Démonstration (scénario conseillé)

1. Ouvrez http://localhost:8502 et connectez-vous avec le compte **technicien**.
2. Dans **Assistant IA**, mode « Réponse sourcée », posez la question :
   *« Quelles sont les principales opérations de maintenance préventive d'une pompe centrifuge Grundfos ? »*
   La réponse cite `[S1 · Grundfos p. 23]`. Le panneau « Sources citées » montre l'extrait exact de la page 23.
3. Posez ensuite les deux questions imposées sur les autres manuels :
   - *« Comment évacuer les condensats d'une installation d'air comprimé Atlas Copco ? »* (cite Atlas Copco p. 77)
   - *« Comment monter un roulement par chauffage selon le manuel SKF ? »* (cite SKF p. 72)
   Joignez aussi une photo d'équipement (par exemple une photo de pompe) : Qwen2.5-VL la décrit, puis la réponse
   cite les pages du manuel correspondant.
4. Demandez *« Historique de l'équipement PMP-101 »*. Les données viennent du serveur MCP.
5. Écrivez *« Ouvrir un ticket pour PMP-101 : fuite au niveau de la garniture mécanique »*. L'IA crée une
   proposition au statut BROUILLON.
   Le workflow se met en pause et propose trois boutons : cliquez sur « Soumettre pour validation ».
6. Demandez *« La pompe PMP-101 est-elle encore sous garantie ? »*. C'est la catégorie « Garantie » : l'outil
   local répond, sans RAG ni MCP.
7. Déconnectez-vous et reconnectez-vous en **responsable**. Dans **Tickets**, validez. L'ordre de travail
   `OT-…` est alors créé par l'outil MCP `create_ticket`. Vous pouvez aussi refuser, avec un motif obligatoire.
   Le journal des transitions montre qui a fait quoi.
8. Montrez aussi :
   - **Recherche documentaire** : recherche par texte, ou par image vers les figures.
   - **État du système** : les contrôles réels.
   - Les modes « Agent autonome ReAct » et « Agent LangChain (middlewares) » : on y voit les appels d'outils.
   - **Documents** : dépôt d'un PDF et extraction (LlamaIndex + PyMuPDF), hors corpus actif.

### Bot WhatsApp (optionnel)

Sans compte Meta : `.venv\Scripts\python -m src.bot.whatsapp_bot --console` (mêmes commandes, même API, mêmes droits).
Avec WhatsApp Cloud API : variables `WHATSAPP_*` dans `.env`, `docker.exe compose --profile bot up -d bot`, puis une
adresse HTTPS publique vers le port 8004 pour le webhook. Pas à pas : `docs/WHATSAPP.md`.
Le bot Telegram d'origine reste utilisable : `.venv\Scripts\python -m src.bot.telegram_bot` (`docs/TELEGRAM.md`).

### n8n (optionnel)

Événements de tickets envoyés à n8n, et alertes n8n transformées en tickets BROUILLON, par webhooks signés. Deux workflows
prêts à importer dans `integrations/n8n/`. Mise en route : `docs/N8N.md`.

### MCP Inspector

Avec le serveur MCP démarré, lancez `npx @modelcontextprotocol/inspector`. Choisissez le transport
« Streamable HTTP », l'URL `http://localhost:8003/mcp` et l'en-tête `X-MaintiDoc-Actor`. Sa valeur est
une assertion signée, produite par :
`.venv\Scripts\python -c "from src.security.tokens import issue_actor_assertion as a; print(a('technicien.demo@maintidoc.local','technicien'))"`.
Elle est valable 120 s.

Le premier appel charge Qwen3 (environ 25 s). Ensuite, une réponse prend environ 20 à 60 s sur une RTX 4060 8 Go.

API (Swagger) : `POST /auth/login`, puis « Authorize » avec le jeton. Vous pouvez ensuite appeler
`POST /ask`, `POST /search`, `GET /history/PMP-101`, `POST /tickets`, `/tickets/{id}/submit`,
`/tickets/{id}/validate` (la réponse contient l'ordre de travail) et `/workflow/{thread_id}/resume`.

## 5. Tests

```powershell
.venv\Scripts\python -m pytest                              # rapides : PGVector, RAG, MCP, tickets, API, UI
.venv\Scripts\python -m pytest -m llm                       # Qwen3 / Qwen2.5-VL réels (quelques minutes)
.venv\Scripts\python -m pytest -m docker                    # pile Docker déployée
```

Les tests utilisent la vraie base PostgreSQL. Ils créent des comptes `*@pytest.maintidoc.local`, supprimés
à la fin. Ils lancent aussi un vrai serveur MCP, interrogé avec le client du SDK MCP officiel.
Le détail des résultats figure dans `FINALIZATION_REPORT.md`.

Évaluations :

```powershell
.venv\Scripts\python -m src.reranking.manuals build        # jeu d'adaptation : 1 138 exemples (voir note ci-dessous)
.venv\Scripts\python -m src.reranking.train                # reranker adapté (data/reranking/models/…)
.venv\Scripts\python -m src.reranking.evaluate_manuals     # nDCG@5 / MRR@10 -> reports/RERANKER_METRICS.md
.venv\Scripts\python -m src.evaluation.run                 # 150 scénarios -> reports/EVALUATION_REPORT.md
.venv\Scripts\python -m src.evaluation.compare_qdrant      # avec / sans BGE-M3-Qdrant -> reports/QDRANT_BGE_METRICS.md
```

Note sur `data/reranking/manuals/dataset.jsonl` : ce fichier contient des extraits des manuels constructeurs et n'est
donc pas versionné. Après extraction des trois manuels, `python -m src.reranking.manuals build` le reconstruit à
l'identique (SHA-256 indiqué dans `dataset_stats.json`), sans appel LLM, à partir de `questions_cache.jsonl` (questions
seules). Il est nécessaire au réentraînement du reranker et aux scénarios « retrieval » de l'évaluation.

Parcours utilisateurs réels contre l'API déployée (technicien, responsable, lecteur ; 25 contrôles) :

```powershell
.venv\Scripts\python -m scripts.verify_journeys          # -> reports/ACCESS_JOURNEYS.md
```

La conformité aux supports du professeur est détaillée dans `docs/AUDIT_CONFORMITE_PROFESSEUR.md`.
L'architecture est décrite dans `docs/ARCHITECTURE.md`.

## 6. Scripts

| Script | Rôle |
|---|---|
| `scripts/create_demo_users.py` | Crée les comptes de démonstration |
| `scripts/verify_journeys.py` | Vérifie les parcours par rôle contre l'API déployée |
| `scripts/download_manuals.py` | Télécharge les 3 manuels depuis leurs URL officielles et vérifie leur SHA-256 |
| `scripts/audit_pages.py` | Compare chaque page indexée au PDF ; `--apply` corrige après sauvegarde -> `reports/PAGE_AUDIT.md` |
| `scripts/fix_page_numbers.py` | Première correction des pages SKF, incomplète, remplacée par `audit_pages.py` |
| `scripts/describe_missing_figures.py` | Décrit avec Qwen2.5-VL les figures non décrites (ajout seul) |
| `src/vectorstore/qdrant_bge.py` | Construit l'index Qdrant + BGE-M3 |
| `src/indexing/indexer.py` | Indexe le corpus (à ne relancer que si le corpus change) |

## 6 bis. Structure du projet

| Dossier / fichier | Contenu |
|---|---|
| `app.py`, `app_pages/` | Interface Streamlit multipage (assistant, recherche, conversations, tickets, historique, corpus, état) |
| `src/api/` | API FastAPI (authentification JWT, rôles, `/ask`, `/analyze`, tickets, workflow, santé) |
| `src/retrieval/`, `src/vectorstore/`, `src/embeddings/` | Recherche hybride (PGVector/CLIP + plein texte + Qdrant/BGE-M3), fusion RRF |
| `src/ingestion/`, `src/indexing/`, `src/multimodal/` | Extraction PDF (PyMuPDF, LlamaIndex, OCR), indexation, descriptions d'images Qwen2.5-VL |
| `src/rag/` | Chaîne RAG LangChain, sorties structurées Pydantic, citations vérifiées, analyse de photo |
| `src/agent/` | Workflow LangGraph (`interrupt()` de validation humaine), agent ReAct, agent `create_agent` + middlewares |
| `src/mcp/` | Serveur MCP (FastMCP, Streamable HTTP / STDIO) et client |
| `src/maintenance/` | Tickets (BROUILLON → EN ATTENTE → VALIDÉ/REFUSÉ), historique, garantie |
| `src/security/`, `src/database/` | Jetons d'approbation, détection d'injection, utilisateurs, connexion PostgreSQL |
| `src/reranking/`, `src/evaluation/` | Reranker (jeu d'adaptation, entraînement, comparaison) ; évaluation sur 150 scénarios |
| `src/bot/` | Bots WhatsApp (démarré par défaut) et Telegram, clients de l'API avec la même logique de commandes |
| `scripts/` | Téléchargement des manuels, comptes de démonstration, parcours par rôle, outils ponctuels |
| `tests/` | Tests pytest (marqueurs `llm` et `docker` pour les tests lents) |
| `data/pdf/metadata/documents_manifest.json` | Sources officielles et SHA-256 des 3 manuels (les PDF ne sont pas versionnés) |
| `reports/` | Rapports mesurés (évaluation, reranker, Qdrant, parcours d'accès) |
| `docs/` | Architecture, audit de conformité, vidéo de démonstration, captures |
| `docker-compose.yml`, `Dockerfile` | Déploiement (PostgreSQL+pgvector, Qdrant, MCP, API, Streamlit) |
| `requirements*.txt` | Dépendances (`requirements-lock.txt` : versions exactes de l'image validée) |

## 7. Limites connues

- Les manuels sont en anglais. Les réponses sont en français, mais les extraits cités restent en anglais.
- Les fragments indexés sont courts (fenêtre CLIP de 77 tokens). Le contexte est donc élargi depuis le texte de la page.
- Toutes les figures n'ont pas de description Qwen2.5-VL indexée (Grundfos 16/17 ; Atlas Copco et SKF partielles).
  La recherche visuelle CLIP fonctionne sur toutes les images.
- L'encodeur CLIP est anglais : les questions sont traduites en mots-clés anglais avant la recherche.
- Qwen3:14b et Qwen2.5-VL se partagent 8 Go de VRAM : le VLM est libéré une minute après usage.
- Les équipements et l'historique sont des données de démonstration.
- Le bot WhatsApp est testé contre l'API réelle avec un faux serveur Meta, pas sur WhatsApp même : il faut un compte
  Meta for Developers et une adresse HTTPS publique. Même limite pour le bot Telegram (pas de jeton).
- n8n est testé en réel pour les deux workflows fournis ; l'envoi vers une messagerie reste à configurer.
- La garantie (dates et durées) et l'historique des équipements sont des données fictives de démonstration.
- `src/indexing/qdrant_indexer.py` et `src/reranking/dataset.py` visent l'ancien corpus fictif et sont conservés
  à titre historique.
