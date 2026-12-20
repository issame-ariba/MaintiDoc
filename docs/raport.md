> **Document historique — première itération (Activité, Partie I)** : RAG sur l'article « Attention Is All You
> Need ». Le projet actuel (3 manuels de maintenance, Qdrant, MCP, validation humaine) est décrit dans
> `README.md`, `docs/ARCHITECTURE.md` et `docs/AUDIT_CONFORMITE_PROFESSEUR.md`.

# Note technique — MaintiDoc, RAG multimodal agentique

## 1. Objectif

Répondre à des questions sur un PDF contenant du texte, des figures et des
tableaux (*Attention Is All You Need*), avec des réponses fondées sur le
document et citant les pages. Tous les modèles sont **open source et exécutés
localement**.

## 2. Modèles et outils retenus

| Rôle | Choix | Justification |
|---|---|---|
| Extraction PDF | **PyMuPDF** (`get_text`, `extract_image`, `find_tables`) | Rapide, extrait texte, images intégrées, tableaux et légendes avec leurs coordonnées |
| Tableau 3 (détaillé) | **pdfplumber** (script dédié `table_extractor.py`) | La détection générique fusionne les cellules du tableau 3 ; extraction par colonnes plus fiable |
| Embeddings multimodaux | **CLIP ViT-B-32** (`laion2b_s34b_b79k`, open_clip) | Texte et images dans un **même espace** de 512 dimensions ; vecteurs normalisés L2 |
| Description des images | **Qwen2.5-VL 3B** (Ollama) | VLM léger (tient dans 8 Go de VRAM), guidé par la légende extraite du PDF |
| Base vectorielle | **ChromaDB** (défaut) ou **PGVector** (PostgreSQL 17 + pgvector 0.8) | Distance cosinus, index HNSW ; choix via `VECTOR_BACKEND` |
| LLM de l'agent (MIND) | **Qwen3 14B** (Ollama) | Supporte l'appel d'outils (*tool calling*), répond en français |
| Orchestration | **LangGraph** (`StateGraph`, `ToolNode`) + LangChain (`@tool`, `ChatOllama`) | Graphe ReAct explicite et traçable |
| Interface | **Streamlit** | Chargement de PDF, questions texte et image, trace ReAct en direct |

## 3. Pipeline d'indexation

1. **Extraction** ([extract_pdf.py](../src/ingestion/extract_pdf.py)) : le texte
   est extrait page par page. Les images de plus de 64 px sont extraites avec leur
   **légende** (bloc « Figure N: … » situé sous l'image) et leur **position**
   (gauche/droite) quand plusieurs images partagent la même légende. Les tableaux
   sont convertis en Markdown, avec une capture PNG de leur zone.
2. **Découpage** : fragments de **60 tokens BPE au plus**, avec 10 tokens de
   chevauchement (`RecursiveCharacterTextSplitter`, longueur mesurée avec le
   tokenizer de CLIP). La fenêtre de CLIP est de 77 tokens.
3. **Description des images** : Qwen2.5-VL reçoit l'image, la légende et la
   position. La légende exacte est préfixée à la description générée. Les
   descriptions sont mises en cache, avec le SHA-256 de l'image comme clé.
4. **Embeddings** : CLIP texte pour les fragments, tableaux et descriptions ;
   CLIP image pour les figures. Chaque vecteur est normalisé
   (`v / ‖v‖`), de sorte que le produit scalaire égale la similarité cosinus.
5. **Stockage** : l'`id` du document est `SHA-256(PDF)[:24]`. Si le même PDF
   est déjà présent, l'indexation est sautée ; avec `--force`, les anciens
   éléments sont supprimés avant la réinsertion. Métadonnées : `type`, `page`,
   `pdf`, `document_id`, `source`, `image`, `caption`, `description`.

Résultat sur *Attention Is All You Need* (11 pages) : **248 éléments**
(192 fragments de texte, 38 fragments de tableau, 3 images et leurs descriptions),
pour environ 95 s d'indexation.

## 4. Recherche multimodale

`rechercher(texte=… | image=…, type_resultat, k)` encode la requête avec CLIP,
puis interroge la base par similarité cosinus.

**Problème observé :** une requête texte obtient environ 0,6 à 0,8 de similarité
avec les textes, mais seulement environ 0,2 à 0,3 avec les images (écart entre
modalités, ou *modality gap*). Dans un classement unique, les images
n'apparaissent jamais. **Solutions mises en place :**
- les descriptions textuelles des figures, comparées au texte de la requête ;
- en mode `tous`, une requête par modalité, puis une fusion :
  k textes + k/3 tableaux + 2 images ;
- une image sortant à la fois par son embedding visuel et par sa description
  n'apparaît qu'une fois.

## 5. Agent ReAct (LangGraph)

```
START → mind (Qwen3 + bind_tools) ──tool_calls?──► body (ToolNode) ──► mind …
                     └── pas d'appel d'outil ──► END
```

- **Outils (BODY)** : `retriever_tool(requete, type_resultat, k)`,
  `image_retriever_tool(chemin_image, k)`, `analyser_image_tool(chemin_image, question)`.
  Leurs docstrings guident le LLM : requête en anglais (CLIP est anglophone),
  choix entre `texte`, `tableau`, `image` et `tous`.
- **Garde-fous** : au plus 4 appels d'outils par question (au-delà, le LLM est
  réinvoqué sans outils pour conclure). Les sorties d'outils sont traitées comme
  des **données, pas des instructions** (protection contre l'injection de
  prompt). Les chemins d'images sont limités au dossier `data/`.
- **Mémoire** : `InMemorySaver`, une conversation par `thread_id` dans Streamlit.

## 6. Résultats des tests (`python -m src.evaluation.test_agent`)

| # | Scénario | Outils appelés par l'agent | Décision | Page attendue retrouvée | Durée |
|---|---|---|---|---|---|
| 1 | Pourquoi l'attention multi-têtes ? | retriever_tool (texte) | ✅ | ✅ p. 4 | 75 s |
| 2 | Scores BLEU du Transformer (big) | retriever_tool (tableau) | ✅ | ✅ p. 8 | 24 s |
| 3 | Retrouver la figure Scaled Dot-Product Attention | retriever_tool (image) | ✅ | ✅ p. 4 | 56 s |
| 4 | Image jointe : identifier + expliquer encodeur/décodeur | analyser_image_tool → image_retriever_tool | ✅ | ✅ p. 3 (sim. 1,00) | 93 s |
| 5 | Comparer multi-têtes et encodage positionnel | 2 × retriever_tool en parallèle | ✅ | ✅ p. 4, 6 | 46 s |
| 6 | Précision de GPT-4 sur MMLU (absente) | retriever_tool | ✅ « l'article ne fournit pas cette information » | — | 15 s |
| 7 | Salutation | aucun outil | ✅ | — | 20 s |

Mesures obtenues sur un portable équipé d'une RTX 4060 (8 Go) : ce sont des
observations, pas des garanties. Le rapport détaillé, avec les traces ReAct
complètes, se trouve dans `reports/agent_tests.md`.

**Exemples de questions et réponses :**

> **Q :** Quels scores BLEU obtient le Transformer (big) sur WMT 2014 anglais-allemand et anglais-français ?
> **R :** Anglais-allemand : 28.4 ; anglais-français : 41.0 [attention_is_all_you_need.pdf, p. 8].

> **Q :** *(image de la Figure 1 jointe)* Identifie cette figure et explique le rôle de l'encodeur et du décodeur.
> **R :** La figure correspond à la Figure 1 (p. 3), l'architecture du Transformer. L'encodeur…, le décodeur… (attention multi-têtes masquée, Linear + Softmax) [p. 3].

> **Q :** Selon cet article, quelle précision GPT-4 obtient-il sur MMLU ?
> **R :** L'article ne fournit pas d'information sur GPT-4 ni sur MMLU.

**Analyse du comportement :** l'agent appelle toujours un outil pour les
questions documentaires et n'en appelle aucun pour une salutation. Il reformule
les questions françaises en requêtes anglaises courtes et choisit correctement
le type de résultat (`tableau` pour des chiffres, `image` pour une figure).
Face à une demande de comparaison, il lance deux recherches séparées. Avec une
image jointe, il enchaîne perception (VLM) puis recherche par image.

## 7. Limites

- **CLIP et le texte** : fenêtre de 77 tokens, donc des fragments très courts
  avec peu de contexte pour le LLM. CLIP est entraîné sur des paires
  image/légende, il est moins performant qu'un modèle dédié au texte (BGE-M3,
  par exemple) et peu adapté au français. Les requêtes sont donc formulées en
  anglais.
- **Écart entre modalités** : les scores texte→image ne sont pas comparables
  aux scores texte→texte. C'est pourquoi on utilise une fusion par modalité
  plutôt qu'un classement unique.
- **VLM 3B** : les descriptions contiennent encore des imprécisions
  (numérotation de figure, flux de données inventés). La légende extraite du
  PDF est donc préfixée comme information fiable.
- **Tableaux** : la détection générique fusionne certaines cellules (tableau 3) ;
  un extracteur dédié a été nécessaire pour ce tableau.
- **Figures vectorielles** : seules les images intégrées au PDF sont extraites,
  pas les schémas dessinés en vectoriel. Pas d'OCR pour les PDF scannés.
- **Latence** : 15 à 90 s par question, car Qwen3 14B est partiellement
  déchargé sur le CPU avec 8 Go de VRAM. `LLM_MODEL=qwen3:8b` est plus rapide.
- **Pas de reranker** ni d'évaluation chiffrée de la recherche (nDCG, MRR) :
  ce sont les étapes suivantes de la feuille de route (Étape 2).
