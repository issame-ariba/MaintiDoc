# Recherche documentaire : comparaison avant / après (21/12/2026)

Les réglages ont été choisis sur VAL (89 questions) et sur un échantillon de TRAIN (160). La partie TEST n'a servi qu'à la
mesure finale (99 scénarios `retrieval`). Une seule page est considérée comme correcte par question.

## Causes trouvées

1. **Pages fausses.** 2 005 fragments de texte SKF portaient encore le numéro imprimé (4 pages trop bas) et 12 fichiers de
   page contenaient le texte d'une autre page. Corrigé et vérifié sur tous les éléments : `reports/PAGE_AUDIT.md`.
2. **Fusion par fragment.** PGVector et Qdrant n'ont pas les mêmes identifiants : une page trouvée par les deux ne cumulait
   jamais ses scores. La fusion se fait maintenant par page.
3. **BGE-M3 dilué.** Seul, il faisait mieux que la fusion complète.
4. **Routage trop strict.** « vis » excluait le manuel SKF, « roue » ne gardait que Grundfos. Seul un fabricant ou un équipement
   nommé filtre encore.
5. **Lenteur.** La requête plein texte recalculait `to_tsvector` sur toute la table : jusqu'à 23 s. L'index est en mémoire
   (chargement ≈ 2 s, puis 2 à 16 ms), avec le même classement.

## Variantes mesurées

| Configuration | VAL R@5 | VAL MRR | TRAIN R@5 | TRAIN MRR |
|---|---|---|---|---|
| Départ : fusion par fragment, routage strict | 0,719 | 0,407 | 0,694 | 0,396 |
| Fusion par page, mêmes poids | 0,719 | 0,542 | 0,669 | 0,500 |
| BGE-M3 seul | 0,854 | 0,655 | 0,775 | 0,657 |
| BGE-M3 3 + BM25 1 + fragments 0,5 + CLIP 0,25, k = 10, routage souple | 0,865 | 0,686 | 0,831 | 0,671 |
| **Idem + reranker multilingue (retenu)** | **0,921** | **0,787** | non mesuré | non mesuré |

Les quatre premières lignes ont été mesurées avant la correction des pages, la dernière après, avec le code de production.

Écartés :

- `bge-reranker-v2-m3` : trop lent sans GPU, mesure non terminée.
- Une liste BGE-M3 en anglais et une liste de titres de section : pas de gain net sur les deux échantillons. Le titre sert
  seulement à garder la dernière place du résultat pour la section visée (ex. Grundfos p. 23, « Maintaining the pump »).
- Vérification géométrique SIFT des photos : +1 bonne page sur 58, pour une dépendance de plus.

## Photo vers figure

58 figures hors scénarios, altérées au hasard (recadrage, rotation, réduction, flou). Compléter la photo en carré avant CLIP
fait passer la bonne page de 33 à 37 et le bon manuel de 55 à 56. Le gain est faible. Plusieurs figures existent à
l'identique sur des pages différentes ; la page exacte n'est alors pas décidable à partir de l'image seule.

## Questions hors sujet

Score du reranker pour la meilleure page : maximum −0,42 sur 16 questions hors sujet, médiane 3,62 sur 45 questions de VAL ;
les deux populations se recouvrent. Le score seul ne peut donc pas décider.

Règle actuelle (`src/rag/chain.py`) : si aucun fabricant ni équipement n'est nommé et que le score est inférieur à 0, Qwen3
classe la question (`TOPIC_PROMPT`, un mot : TECHNICAL ou GENERAL, « TECHNICAL » en cas de doute). Une question classée
GENERAL est refusée sans autre appel au LLM. Si la classification échoue (Ollama indisponible), le seuil −2,5 décide.
Au-dessus de 0, la consigne de réponse décide, et une réponse fondée sur des sources faibles n'est jamais « certaine ».

Mesures du 21/12/2026 avec Qwen3 réel, sur des questions extérieures aux 150 scénarios (questions VAL et TEST du jeu
d'adaptation du reranker, et questions hors sujet rédigées pour l'essai), avec la recherche de production :

| Jeu | Refus à tort, première consigne | Refus à tort, consigne retenue | Hors sujet refusées |
|---|---|---|---|
| Mise au point (60 maintenance, 20 hors sujet) | 5/60 | 0/60 | 20/20 |
| Contrôle (127 maintenance, 25 hors sujet) | 8/127 | 1/127 | 24/25 |
| Nouveau jeu, rédigé avant l'essai (24 techniques courtes, 16 générales) | 2/24 | 0/24 | 16/16 |

Sur les 13 questions de maintenance que la première consigne classait hors sujet, 9 avaient un score supérieur à 0 et
n'étaient donc jamais soumises à la classification ; dans 12 cas sur 13, la page attendue figurait dans les sources. Il
s'agissait d'erreurs de classification (comparaisons de machines, composants ou matériaux sans nom de machine, questions
vagues), pas d'échecs de la recherche. Le jeu de contrôle a servi deux fois (première consigne, puis consigne retenue) ;
la dernière précision de la consigne (déchets, produits dangereux, sécurité, réglementation) a été vérifiée sur le nouveau jeu.

Restent : « Quels sont les avantages de l'énergie récupérée dans les pays nordiques ? » (refusée à tort) et « Comment faire
cuire un œuf dur ? », dont le score dépasse 0 : c'est alors Qwen3 qui répond que les manuels ne traitent pas le sujet
(test réel `test_question_without_answer_in_the_manuals_gets_no_citation`).

Consigne de réponse : une formule de refus imposée (essai du 21/12) faisait refuser des questions dont la réponse était
dans les sources (RAG-04, RAG-05). Trois formulations comparées sur les mêmes sources donnent des taux équivalents
(14 ou 15 réponses sourcées sur 19 questions difficiles, 0 sur 6 questions industrielles hors corpus) et les refus varient
d'une exécution à l'autre : la consigne d'origine, validée sur les 150 scénarios, est conservée.
