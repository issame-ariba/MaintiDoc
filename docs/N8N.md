# Intégration n8n

n8n automatise ce qui entoure les tickets. Il ne prend jamais la décision : seul un humain soumet un ticket, et seul
un responsable le valide ou le refuse.

| Sens | Déclencheur | Effet |
|---|---|---|
| MaintiDoc → n8n | création, soumission, validation, refus, annulation, ordre de travail | webhook signé vers `N8N_WEBHOOK_URL` |
| n8n → MaintiDoc | alerte de supervision | `POST /integrations/n8n/alerts` crée un ticket **BROUILLON** |

## Sécurité

- Signature HMAC-SHA256 du corps brut dans les deux sens (`X-MaintiDoc-Signature`), horodatage valable 5 minutes.
- Identifiant d'événement unique : une alerte renvoyée ne crée pas de second brouillon ; le même identifiant avec un
  autre contenu est refusé (409).
- Le compte `N8N_ACTOR_EMAIL` limite les équipements accessibles. Le canal n8n ne peut ni soumettre, ni valider, ni refuser.
- Aucune adresse e-mail n'est transmise à n8n, seulement le rôle de l'auteur.
- HTTPS est exigé si n8n n'est pas sur la machine locale. Les secrets restent dans `.env`.
- Les événements sont enregistrés dans la même transaction que le ticket, puis envoyés avec 6 essais au plus. Une panne
  de n8n ne bloque jamais MaintiDoc.

## Mise en route

1. Dans `.env` (voir `.env.example`), définir `N8N_WEBHOOK_SECRET` (32 caractères ou plus), `SUPERVISION_TOKEN`
   (24 ou plus), `N8N_WEBHOOK_URL=http://n8n:5678/webhook/maintidoc-tickets` et `N8N_ACTOR_EMAIL` (un compte technicien).
   Pour générer un secret : `python -c "import secrets; print(secrets.token_urlsafe(36))"`.
2. Démarrer :

   ```powershell
   docker.exe compose --profile n8n up -d n8n api
   ```
3. Importer et publier les deux workflows :

   ```powershell
   docker.exe cp integrations/n8n/evenements_tickets.json maintidoc-n8n:/tmp/e.json
   docker.exe cp integrations/n8n/alerte_vers_brouillon.json maintidoc-n8n:/tmp/a.json
   docker.exe exec maintidoc-n8n n8n import:workflow --input=/tmp/e.json
   docker.exe exec maintidoc-n8n n8n import:workflow --input=/tmp/a.json
   docker.exe exec maintidoc-n8n n8n publish:workflow --id=maintidocEvents01
   docker.exe exec maintidoc-n8n n8n publish:workflow --id=maintidocAlert001
   docker.exe compose --profile n8n restart n8n
   ```
4. Envoyer une alerte d'essai (PowerShell) :

   ```powershell
   $alerte = @{ alert_id='essai-0001'; equipment_id='PMP-101'; title='Vibration élevée'; description='9,2 mm/s'; priority='haute' } | ConvertTo-Json
   Invoke-RestMethod -Method Post http://localhost:5678/webhook/supervision-alerte -ContentType 'application/json; charset=utf-8' -Headers @{ 'X-Supervision-Token' = '<SUPERVISION_TOKEN>' } -Body $alerte
   ```

   La réponse contient `"status": "brouillon"` ; le ticket apparaît dans la page Tickets.

L'état de l'intégration (envois livrés, en attente, abandonnés) est visible dans `GET /health`, clé `n8n`.

## Ce qui a été testé

- `tests/test_n8n.py` : 12 tests contre l'API et PostgreSQL réels.
- Essai réel le 21/12/2026 avec n8n 3.6.8 dans Docker : alerte acceptée et brouillon créé, doublon reconnu, émetteur
  sans jeton et événement mal signé rejetés, événements création / soumission / refus livrés au premier essai.

Non testé : l'envoi vers Slack, Teams ou une messagerie (le workflow prépare le texte de la notification, le nœud
d'envoi est à ajouter), et n8n utilisé comme client du serveur MCP.
