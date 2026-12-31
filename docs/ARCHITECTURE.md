# MaintiDoc — note de cadrage et architecture (L1.1)

Assistant documentaire de maintenance industrielle, multimodal et agentique. Il répond à partir de trois manuels
constructeurs (Grundfos CR, Atlas Copco Compressed Air Manual, SKF Bearing Maintenance Handbook), en citant document et
page. Il prépare des demandes d'intervention, mais **ne pilote jamais d'équipement** et **ne crée aucun ordre de travail
sans validation humaine explicite**.

Les PDF alimentent le RAG ; aucun LLM n'est entraîné ni affiné sur eux. Seul un petit reranker a été adapté, puis
évalué (`reports/RERANKER_METRICS.md`).

## 1. Vue d'ensemble

```mermaid
flowchart LR
    subgraph Clients
        UI[Streamlit :8502]
        BOT[Bot Discord, messages privés]
        SW[Swagger / clients HTTP]
    end
    UI --> CORE
    BOT -->|X-Bot-Token + compte lié| API[FastAPI :8002]
    SW --> API
    API --> CORE
    subgraph CORE[Cœur applicatif Python]
        WF[Workflow LangGraph<br/>interrupt = revue humaine]
        AG[Agents : ReAct LangGraph<br/>et create_agent + middlewares]
        RAG[Chaîne RAG<br/>sorties Pydantic citées]
        HY[Recherche hybride<br/>RRF par page + reranking multilingue]
        TK[Tickets + validation<br/>jeton d'approbation]
    end
    WF --> RAG
    AG --> RAG
    RAG --> HY
    HY --> PG[(PostgreSQL + PGVector :5433<br/>21 774 éléments CLIP)]
    HY --> QD[(Qdrant :6333<br/>2 256 passages BGE-M3)]
    WF --> MCPC[Client MCP]
    TK --> MCPC
    MCPC -->|Streamable HTTP + identité JWT| MCPS[Serveur MCP :8003]
    MCPS --> PG
    TK -->|webhook signé, file d'envoi| N8N[n8n :5678, optionnel]
    N8N -->|alerte signée = BROUILLON| API
    RAG --> OL[Ollama de l'hôte :11434<br/>qwen3:14b · qwen2.5vl:3b · bge-m3]
    HY --> OL
```

## 2. Pipeline documentaire

1. **Extraction** (`src/ingestion/`) : LlamaIndex PDFReader, repli PyMuPDF ; OCR local (RapidOCR) pour les pages sans
   couche texte ; tableaux et figures extraits avec leur page.
2. **Indexation**
   - PGVector `maintidoc_clip_vit_b32` : fragments texte, tableaux, images et descriptions Qwen2.5-VL, encodés par
     CLIP ViT-B-32 (512 dimensions), avec les métadonnées document, version, page et famille.
   - Qdrant `maintidoc_manuals_bge_m3` : fenêtres de 110 mots par page, encodées par BGE-M3 (1 024 dimensions).
3. **Recherche** (`src/retrieval/hybrid.py`)
   - Filtrage par rôle et par corpus actif ; filtre par manuel si le fabricant ou l'équipement est nommé, bonus sinon.
   - Quatre listes : BGE-M3 sur la question d'origine (poids 3), BM25 sur les passages de page (1), plein texte IDF sur
     les fragments (0,5), CLIP dense (0,25). L'index lexical est en mémoire (`src/retrieval/lexical.py`).
   - Fusion RRF par page, reranking multilingue des 10 premières pages (`RAG_RERANK=multi`), repli sur l'ordre de fusion.
   - Page absente ou hors du document : citée « page non établie », avec une incertitude élevée.
4. **Génération** (`src/rag/chain.py`) : Qwen3:14b, marqueurs `[S#]` vérifiés contre les sources récupérées, réponse
   `MaintiDocAnswer` (citations, incertitude, clarification). Les photos passent d'abord par Qwen2.5-VL
   (`src/rag/photo.py`). Questions hors sujet : si le score du reranker est inférieur à 0 et qu'aucun fabricant ni
   équipement n'est nommé, Qwen3 classe d'abord la question (TECHNICAL ou GENERAL) ; GENERAL → refus sans citation.
   Si cette classification échoue, le seuil −2,5 décide (`reports/RETRIEVAL_V2.md`).

## 3. Workflow agentique et validation humaine

```mermaid
stateDiagram-v2
    [*] --> understand
    understand --> warranty: catégorie Garantie
    understand --> documents: Documentation et photo
    warranty --> respond: outil local consulter_garantie
    documents --> history: MCP get_equipment_history
    history --> open_tickets: MCP get_open_tickets
    open_tickets --> draft: brouillon si demandé
    draft --> respond
    respond --> human_review: brouillon créé
    respond --> [*]
    human_review --> [*]: interrupt() puis soumettre, garder ou annuler (initiateur seulement)
```

Cycle d'un ticket (`src/maintenance/tickets.py`) :

- BROUILLON → EN ATTENTE DE VALIDATION → VALIDÉ ou REFUSÉ (motif obligatoire) ; un brouillon peut être ANNULÉ.
- La validation par un responsable, qui ne peut pas être l'auteur, émet un jeton signé à usage unique. Ce jeton est lié
  au validateur et à l'empreinte SHA-256 du contenu.
- L'outil MCP `create_ticket(equipment_id, title, description, approval_token)` exige ce jeton et crée l'ordre de travail
  `OT-AAAA-NNNNN` de façon idempotente.
- Les canaux IA et MCP ne peuvent jamais valider.

## 4. Sécurité

- **Identité.** Sessions API (jeton Bearer). Côté MCP, assertion JWT signée en en-tête, jamais en argument d'outil.
  Pour Discord, liaison du compte par code à usage unique ; le bot ne répond qu'en message privé et ouvre lui-même
  une connexion sortante vers Discord (aucun port exposé).
- **Autorisations.** Vérifiées côté serveur : rôles lecteur, technicien et responsable, plus périmètre machines par
  utilisateur.
- **Entrées.** Détection et nettoyage des injections de prompt (`src/security/input_validator.py`), limite de débit,
  limite d'appels d'outils, journal `access_logs`.
- **Secrets.** Uniquement dans `.env` (non versionné) ; mots de passe faibles refusés.

## 5. Déploiement

Docker Compose : services `postgres`, `qdrant`, `mcp`, `api` et `streamlit`. Ollama tourne sur l'hôte et est joint via
`host.docker.internal`. Les dépendances exactes de l'image sont figées dans `requirements-lock.txt`. Les modèles sont
désignés par leur nom et leur version : Ollama `qwen3:14b`, `qwen2.5vl:3b` et `bge-m3` ; CLIP `ViT-B-32 laion2b_s34b_b79k` ;
le reranker adapté a son propre manifeste.

Installation et démonstration : voir `README.md`. Mesures : `reports/`. Conformité : `docs/AUDIT_CONFORMITE_PROFESSEUR.md`.
