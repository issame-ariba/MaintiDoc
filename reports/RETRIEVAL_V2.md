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

Score du reranker pour la meilleure page : maximum −0,42 sur 16 questions hors sujet, médiane 3,62 sur 45 questions de VAL.
Les deux populations se recouvrent entre −2,2 et −0,4. Sous −2,5 (8 questions hors sujet sur 16, aucune de VAL), MaintiDoc
répond sans LLM que les manuels ne contiennent pas la réponse, sauf si la question nomme un équipement ou un fabricant. Au-dessus, la consigne donnée à Qwen3 décide, et une réponse
fondée sur des sources faibles n'est jamais annoncée comme certaine.
