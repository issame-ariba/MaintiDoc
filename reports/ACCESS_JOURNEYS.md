# Parcours utilisateurs et contrôles d'accès (L1.6)

Généré le 2026-12-29T11:42:29+00:00 par `python -m scripts.verify_journeys` contre http://localhost:8002 — **25/25 contrôles réussis**.

| Contrôle | Résultat |
|---|---|
| login mauvais mot de passe refusé | réussi |
| route protégée sans jeton -> 401 | réussi |
| /auth/me responsable | réussi |
| /documents = 3 manuels | réussi |
| /equipment technicien (périmètre) | réussi |
| lecteur : recherche documentaire SKF | réussi |
| historique MCP PMP-101 (technicien) | réussi |
| lecteur : historique refusé | réussi |
| lecteur : création ticket refusée | réussi |
| technicien : équipement hors périmètre refusé | réussi |
| technicien : brouillon créé | réussi |
| champs exigés présents | réussi |
| technicien : validation de son propre brouillon refusée | réussi |
| soumission -> en attente de validation | réussi |
| technicien : validation refusée (rôle) | réussi |
| validation avec empreinte de contenu erronée refusée | réussi |
| responsable : ticket validé | réussi |
| ordre de travail créé par MCP create_ticket | réussi |
| jeton d'approbation jamais renvoyé | réussi |
| re-transmission refusée (idempotence) | réussi |
| journal des transitions | réussi |
| refus sans motif refusé | réussi |
| responsable : refus motivé | réussi |
| technicien : annulation de son brouillon | réussi |
| lecteur : liste des tickets refusée ou vide | réussi |
