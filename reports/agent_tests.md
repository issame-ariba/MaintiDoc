# Tests de l'agent RAG multimodal

_Exécution du 2026-11-14 16:01_


## 1. Texte — attention multi-têtes

**Question :** D'après Attention Is All You Need, pourquoi le Transformer utilise-t-il une attention multi-têtes plutôt qu'une seule tête ?

**Trace ReAct :**

- `16.4s` **Action** → `retriever_tool` `{"requete": "why does Transformer use multi-head attention instead of single-head attention", "type_resultat": "texte", "k": 5}`
- `56.4s` **Observation** ← S1 texte p.2 (0.72), S2 texte p.4 (0.71), S3 texte p.2 (0.70), S4 texte p.2 (0.70), S5 texte p.5 (0.68)

**Réponse finale :**

Le Transformer utilise une attention multi-têtes plutôt qu'une seule tête pour permettre au modèle de prendre en compte simultanément des informations provenant de sous-espaces de représentation différents, à différentes positions. Avec une seule tête, le processus d'agrégation des informations réduit la résolution effective, ce qui est compensé par l'utilisation de l'attention multi-têtes, comme décrit dans la section 3.2 du document [attention_is_all_you_need.pdf, p. 2].

**Analyse :** décision outil correcte = True · pages récupérées = [2, 4, 5] · page attendue retrouvée = True · pages citées = [2] · durée = 75 s


## 2. Tableau — scores BLEU

**Question :** Quels scores BLEU obtient le Transformer (big) sur WMT 2014 anglais-allemand et anglais-français ?

**Trace ReAct :**

- `7.3s` **Action** → `retriever_tool` `{"requete": "BLEU scores Transformer (big) WMT 2014 English-German English-French", "type_resultat": "tableau", "k": 5}`
- `8.4s` **Observation** ← S1 tableau p.8 (0.57), S2 tableau p.9 (0.50), S3 tableau p.9 (0.49), S4 tableau p.9 (0.49), S5 tableau p.9 (0.49)

**Réponse finale :**

Le Transformer (big) obtient les scores BLEU suivants sur WMT 2014 :

- Pour l'anglais-allemand : 28.4
- Pour l'anglais-français : 41.0

Ces résultats sont présentés dans le document "attention_is_all_you_need.pdf", page 8 [attention_is_all_you_need.pdf, p. 8].

**Analyse :** décision outil correcte = True · pages récupérées = [8, 9] · page attendue retrouvée = True · pages citées = [8] · durée = 24 s


## 3. Figure — recherche texte -> image

**Question :** Retrouve la figure qui montre le Scaled Dot-Product Attention et explique les opérations représentées.

**Trace ReAct :**

- `5.4s` **Action** → `retriever_tool` `{"requete": "Scaled Dot-Product Attention", "type_resultat": "image", "k": 1}`
- `5.7s` **Observation** ← S1 image p.4 (0.65)

**Réponse finale :**

La figure qui montre le **Scaled Dot-Product Attention** se trouve dans le document **"attention_is_all_you_need.pdf"**, à la page 4 [attention_is_all_you_need.pdf, p. 4]. 

La figure illustre le mécanisme de **Scaled Dot-Product Attention**, qui est une opération clé dans les modèles de réseau de neurones basés sur l'attention. Voici les opérations représentées :

1. **Transformation linéaire** : Les vecteurs de requête (Q), clé (K) et valeur (V) sont obtenus via des transformations linéaires appliquées aux entrées.
2. **Calcul du produit scalaire** : Les vecteurs Q et K sont multipliés entre eux pour obtenir une matrice de scores d'attention.
3. **Échelle par √d_k** : Le produit scalaire est divisé par la racine carrée de la dimension des clés (d_k) pour stabiliser les valeurs.
4. **Fonction softmax** : Les scores d'attention sont transformés en probabilités via la fonction softmax.
5. **Combinaison des valeurs** : Les probabilités sont multipliées par les vecteurs de valeur (V) et les résultats sont additionnés pour obtenir la sortie finale.

Cette figure est une représentation visuelle clé pour comprendre comment l'attention est calculée dans les modèles de type Transformer.

**Analyse :** décision outil correcte = True · pages récupérées = [4] · page attendue retrouvée = True · pages citées = [4] · durée = 56 s


## 4. Hybride — image utilisateur + texte

**Question :** Voici une figure. Identifie-la dans le document et explique le rôle de l'encodeur et du décodeur en citant les pages.

**Image jointe :** `data/queries/test_figure_architecture.png`

**Trace ReAct :**

- `8.6s` **Action** → `analyser_image_tool` `{"question": "Quelle est la description de cette figure et quel est le rôle de l'encodeur et du décodeur ?", "chemin_image": "data/queries/test_figure_architecture.png"}`
- `23.6s` **Observation** ← {"analyse_vlm": "La figure représente un modèle d'apprentissage automatique pour une tâche de traitement des langues naturelles ou machine learning en général. Il s’agit probablement d’un réseau neuronal bidirectionnel avec attention multi-heads à chaque étape.\n\nL'encodateur prend comme entrée les
- `49.7s` **Action** → `image_retriever_tool` `{"chemin_image": "data/queries/test_figure_architecture.png", "k": 1}`
- `49.9s` **Observation** ← S1 image p.3 (1.00), S2 texte p.6 (0.35)

**Réponse finale :**

La figure jointe correspond à la Figure 1 du document "attention_is_all_you_need.pdf", page 3. Elle représente l'architecture du modèle Transformer.

### Rôle de l'encodeur et du décodeur :
- **Encodeur** : Il transforme les entrées textuelles en embeddings via l'Input Embedding, puis applique une attention multi-heads pour capturer les relations entre les mots. Les sorties passent ensuite par des couches Add & Norm. L'encodeur est responsable de capturer les représentations contextuelles des entrées [attention_is_all_you_need.pdf, p. 3].
- **Décodeur** : Il traite les sorties de l'encodeur en appliquant un Output Embedding, puis une attention multi-heads masquée (pour éviter les dépendances futures) avec une encodage positionnel. Les sorties finales passent par une couche linéaire et un Softmax pour produire les probabilités de prédiction [attention_is_all_you_need.pdf, p. 3].

Cette architecture permet au modèle de traiter les séquences d'entrée et de sortie de manière parallèle, contrairement aux modèles séquentiels comme les RNN.

**Analyse :** décision outil correcte = True · pages récupérées = [3, 6] · page attendue retrouvée = True · pages citées = [3] · durée = 93 s


## 5. Hybride — comparaison multi-recherches

**Question :** Compare le rôle de l'attention multi-têtes et de l'encodage positionnel sinusoïdal. Fais une recherche séparée pour chacun.

**Trace ReAct :**

- `11.1s` **Action** → `retriever_tool` `{"k": 5, "requete": "multi-head attention role", "type_resultat": "texte"}`
- `11.1s` **Action** → `retriever_tool` `{"requete": "sinusoidal positional encoding role", "type_resultat": "texte", "k": 5}`
- `11.3s` **Observation** ← S1 texte p.4 (0.77), S2 texte p.9 (0.70), S3 texte p.2 (0.70), S4 texte p.2 (0.68), S5 texte p.5 (0.68)
- `11.3s` **Observation** ← S1 texte p.6 (0.77), S2 texte p.9 (0.76), S3 texte p.6 (0.74), S4 texte p.6 (0.73), S5 texte p.9 (0.70)

**Réponse finale :**

### Rôle de l'attention multi-têtes

L'attention multi-têtes permet au modèle de porter une attention simultanée à l'information provenant de sous-espaces de représentation différents, à différentes positions. Avec une seule tête d'attention, la moyenne inhibe cette capacité [attention_is_all_you_need.pdf, p. 4].

### Rôle de l'encodage positionnel sinusoïdal

L'encodage positionnel sinusoïdal est choisi car il peut permettre au modèle d'extrapoler à des longueurs de séquence plus longues que celles rencontrées pendant l'entraînement. Chaque dimension de l'encodage positionnel correspond à une sinusoïde, et les longueurs d'onde forment une progression géométrique de 2π à 10000 · 2π [attention_is_all_you_need.pdf, p. 6].

**Analyse :** décision outil correcte = True · pages récupérées = [2, 4, 5, 6, 9] · page attendue retrouvée = True · pages citées = [4, 6] · durée = 46 s


## 6. Information absente

**Question :** Selon cet article, quelle précision GPT-4 obtient-il sur le benchmark MMLU ?

**Trace ReAct :**

- `6.1s` **Action** → `retriever_tool` `{"type_resultat": "texte", "k": 1, "requete": "GPT-4 precision on MMLU benchmark"}`
- `6.1s` **Observation** ← S1 texte p.8 (0.61)

**Réponse finale :**

L'article mentionné ne fournit pas d'information sur la précision de GPT-4 sur le benchmark MMLU. Les données présentes concernent des modèles comme GNMT + RL et ConvS2S, mais ne font pas référence à GPT-4 ou au benchmark MMLU.

**Analyse :** décision outil correcte = True · pages récupérées = [8] · page attendue retrouvée = None · pages citées = [] · durée = 15 s


## 7. Hors sujet (pas d'outil attendu)

**Question :** Bonjour ! Qui es-tu et que peux-tu faire ?

**Trace ReAct :**


**Réponse finale :**

Bonjour ! Je suis MaintiDoc, un assistant documentaire multimodal. Je peux vous aider à trouver des informations dans des documents PDF indexés, que ce soit du texte, des tableaux ou des figures. Je suis capable de :

- Rechercher des informations spécifiques dans des documents (texte, chiffres, explications).
- Trouver des figures ou schémas similaires à une image fournie.
- Décrire le contenu d'une image fournie par l'utilisateur.

N'hésitez pas à me poser des questions ou à me fournir des images pour que je puisse vous aider !

**Analyse :** décision outil correcte = True · pages récupérées = [] · page attendue retrouvée = None · pages citées = [] · durée = 20 s


## Synthèse

| # | Scénario | Outils appelés | Décision OK | Page attendue retrouvée | Pages citées | Durée |
|---|---|---|---|---|---|---|
| 1 | Texte — attention multi-têtes | retriever_tool | True | True | [2] | 75 s |
| 2 | Tableau — scores BLEU | retriever_tool | True | True | [8] | 24 s |
| 3 | Figure — recherche texte -> image | retriever_tool | True | True | [4] | 56 s |
| 4 | Hybride — image utilisateur + texte | analyser_image_tool, image_retriever_tool | True | True | [3] | 93 s |
| 5 | Hybride — comparaison multi-recherches | retriever_tool, retriever_tool | True | True | [4, 6] | 46 s |
| 6 | Information absente | retriever_tool | True | None | — | 15 s |
| 7 | Hors sujet (pas d'outil attendu) | — | True | None | — | 20 s |