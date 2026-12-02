# MaintiDoc

## Rapport du projet — RAG multimodal agentique

MaintiDoc est une application de question-réponse documentaire qui analyse un PDF
contenant du **texte**, des **tableaux** et des **images**. Le document est indexé
dans une base vectorielle, puis interrogé par un agent ReAct capable de choisir
entre une recherche textuelle, une recherche visuelle ou l'analyse d'une image.

La démonstration utilise *Attention Is All You Need* et fonctionne avec des
modèles open source exécutés localement.

## 1. Objectifs

- Extraire le contenu texte, les figures et les tableaux d'un PDF.
- Rechercher simultanément dans le texte et les images.
- Générer des réponses soutenues par les pages du document.
- Afficher la trace des décisions de l'agent : raisonnement, outils et observations.
- Permettre à l'utilisateur de joindre une image à sa question.

## 2. Architecture

```text
PDF
  |
  +--> Texte par page ----------------+
  +--> Images -------------------------+--> CLIP
  +--> Tableaux -----------------------+
                                          |
                                          v
                                      ChromaDB
                                          |
Question utilisateur --> LangGraph Agent --> Outils
                              |                |
                          Qwen3 14B      Retriever texte
                          via Ollama     Retriever image
                                         Analyseur VLM
                              |
                              v
                     Réponse avec citations
```

Le fonctionnement ReAct suit le cycle :

```text
Question -> raisonnement -> appel d'outil -> observation -> raisonnement -> réponse
```

| Composant | Technologie |
|---|---|
| Interface | Streamlit |
| Extraction PDF | PyMuPDF, pdfplumber |
| Embeddings texte/image | OpenCLIP CLIP ViT-B-32 |
| Description des figures | Qwen2.5-VL 3B via Ollama |
| Agent | LangGraph, LangChain |
| LLM | Qwen3 14B via Ollama |
| Base vectorielle | ChromaDB par défaut |
| Alternative vectorielle | PostgreSQL + PGVector |

## 3. Pipeline d'indexation

1. Extraction du texte page par page.
2. Détection des tableaux et conversion en Markdown.
3. Extraction des images et association aux légendes du document.
4. Découpage du texte en fragments d'au plus 60 tokens avec chevauchement.
5. Encodage des textes, tableaux et descriptions avec CLIP.
6. Encodage des figures avec CLIP image.
7. Description optionnelle des figures par Qwen2.5-VL.
8. Stockage dans ChromaDB avec le nom du PDF, le numéro de page et les chemins
   relatifs des sources.

Pour le document d'exemple, l'index contient **248 éléments** :

- 192 fragments de texte ;
- 38 fragments de tableaux ;
- 3 images ;
- descriptions et métadonnées associées.

## 4. Agent et outils

L'agent dispose de trois outils :

- `retriever_tool` : recherche des passages, explications ou tableaux.
- `image_retriever_tool` : recherche des éléments visuellement proches d'une image.
- `analyser_image_tool` : analyse une image jointe avec le VLM.

Les résultats sont retournés sous forme de sources structurées contenant le type,
le document, la page, la similarité cosinus et le contenu utile. L'agent cite les
pages des informations utilisées.

Les limites sont également renforcées :

- quatre appels d'outils au maximum par question ;
- les contenus trouvés sont considérés comme des données et non comme des instructions ;
- les chemins d'images sont limités au dossier `data/`.

## 5. Interface

### Onglet Agent RAG

Cet onglet permet de poser une question, de joindre une image facultative et de
suivre la trace ReAct de l'agent.

![Interface Agent RAG](docs/screens/interface_agent.png)

### Onglet Recherche multimodale

Cet onglet effectue une recherche directe par texte ou image, sans passage par le
LLM. Les résultats peuvent être filtrés entre texte, tableau et image.

![Recherche multimodale](docs/screens/interface_recherche.png)

### Onglet Contenu extrait

Cet onglet présente les pages, les images et les tableaux extraits du document.

![Contenu extrait](docs/screens/interface_contenu.png)

## 6. Résultats des tests

Le rapport détaillé des scénarios est disponible dans
[reports/agent_tests.md](reports/agent_tests.md).

| Scénario | Décision | Résultat |
|---|---|---|
| Rôle de l'attention multi-têtes | `retriever_tool` | Réponse correcte, page 2 retrouvée |
| Scores BLEU du Transformer | `retriever_tool` tableau | Scores 28.4 et 41.0 retrouvés, page 8 |
| Figure Scaled Dot-Product Attention | `retriever_tool` image | Figure retrouvée, page 4 |
| Image jointe : architecture Transformer | VLM puis recherche image | Figure 1 identifiée, page 3 |
| Comparaison attention/encodage positionnel | Deux recherches séparées | Pages 4 et 6 retrouvées |
| Information absente | Recherche effectuée | Absence de l'information signalée |
| Salutation hors sujet | Aucun outil | Réponse directe |

Les sept décisions automatisées ont été correctes. Pour les questions ayant une
réponse attendue dans le document, la bonne page a été retrouvée dans les résultats.

Exemples de réponses :

- Transformer big, anglais-allemand : **28.4** ;
- Transformer big, anglais-français : **41.0** ;
- Figure 1 identifiée comme l'architecture du Transformer ;
- GPT-4/MMLU signalés comme absents de l'article.

## 7. Installation

### Prérequis

- Windows ;
- Python 3.12 ;
- Ollama ;
- éventuellement un GPU NVIDIA pour accélérer les modèles.

### Installation Python

Depuis PowerShell :

```powershell
cd C:\Users\pc\OneDrive\Desktop\MaintiDoc

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

### Installation des modèles Ollama

```powershell
ollama pull qwen3:14b
ollama pull qwen2.5vl:3b
```

Vérifier que Ollama répond :

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

## 8. Lancement

### Application Streamlit

```powershell
cd C:\Users\pc\OneDrive\Desktop\MaintiDoc
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Puis ouvrir `http://localhost:8501`.

Dans l'application :

1. cliquer sur **PDF d'exemple** ;
2. cliquer sur **Indexer** ;
3. poser une question dans l'onglet **Agent RAG** ;
4. joindre une image si nécessaire ;
5. consulter les résultats dans les autres onglets.

### Indexation en ligne de commande

```powershell
python -m src.indexing.indexer data/pdf/attention_is_all_you_need.pdf
python -m src.indexing.indexer data/pdf/attention_is_all_you_need.pdf --force
```

### Tests de l'agent

```powershell
python -m src.evaluation.test_agent
```

Le rapport est écrit dans `reports/agent_tests.md`.

## 9. Configuration optionnelle

Créer un fichier `.env` à la racine :

```dotenv
VECTOR_BACKEND=chroma
LLM_MODEL=qwen3:14b
VLM_MODEL=qwen2.5vl:3b
CLIP_DEVICE=cpu
MAX_TOOL_CALLS=4
```

Pour PGVector :

```dotenv
VECTOR_BACKEND=pgvector
DB_HOST=localhost
DB_PORT=5432
DB_NAME=maintidoc
DB_USER=postgres
DB_PASSWORD=<mot-de-passe>
```

## 10. Structure du projet

```text
app.py                         Interface Streamlit
src/
  ingestion/                   Extraction du PDF
  embeddings/                  Embeddings CLIP
  indexing/                    Construction de l'index
  vectorstore/                 ChromaDB / PGVector
  retrieval/                   Recherche multimodale
  agent/                       Outils LangGraph
  multimodal/                  Analyseur VLM
  evaluation/                  Tests automatisés
data/
  pdf/                         PDF source
  processed/                   Données extraites
  chroma_db/                   Base vectorielle
  queries/                     Images jointes
reports/
  agent_tests.md               Résultats détaillés
docs/
  raport.md                    Analyse technique
  demo_maintidoc.mp4           Vidéo de démonstration complète
  screens/                     Captures de l'interface
```

## 11. Limites

- CLIP est principalement entraîné sur des couples image-légende et la fenêtre
  textuelle est limitée à 77 tokens.
- L'écart de représentation entre texte et image peut être visible dans les scores.
- Le VLM 3B peut faire des erreurs sur certains schémas.
- Les PDF scannés nécessitent une étape OCR qui n'est pas encore intégrée.
- Les grandes réponses locales peuvent être limitées par la mémoire GPU/CPU.
- Les mesures de temps dépendent du matériel et ne sont pas des garanties.

## 12. Documents associés

- [Rapport technique](docs/raport.md)
- [Vidéo de démonstration](docs/demo_maintidoc.mp4)
- [Rapport complet des tests](reports/agent_tests.md)
