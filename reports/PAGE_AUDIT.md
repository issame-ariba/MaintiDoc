# Audit des numéros de page

Généré le 21/12/2026 09:22 par `python -m scripts.audit_pages`. Chaque fragment de texte est recherché dans toutes les pages physiques du PDF ; pour un tableau ou une figure, le fichier extrait doit porter le numéro de la page enregistrée.

| Manuel | Élément | Correct | Mauvaise page | Non vérifiable | Autre |
|---|---|---|---|---|---|
| Grundfos | texte | 441 | 0 | 1 | 0 |
| Grundfos | tableau | 274 | 0 | 0 | 0 |
| Grundfos | figure | 112 | 0 | 0 | 0 |
| Grundfos | fichier | 36 | 0 | 0 | 0 |
| Atlas Copco | texte | 1395 | 0 | 28 | 0 |
| Atlas Copco | tableau | 172 | 0 | 0 | 0 |
| Atlas Copco | figure | 644 | 0 | 0 | 0 |
| Atlas Copco | fichier | 148 | 0 | 0 | 0 |
| SKF | texte | 5696 | 0 | 3 | 0 |
| SKF | tableau | 12668 | 0 | 0 | 0 |
| SKF | figure | 340 | 0 | 0 | 0 |
| SKF | fichier | 454 | 0 | 0 | 0 |

« Non vérifiable » : fragments sans contenu reconnaissable dans la couche texte (repères d'imprimerie hors cadre, pages lues par OCR). Leur page est celle du fichier extrait.
