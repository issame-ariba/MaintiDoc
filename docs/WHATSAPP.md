# Bot WhatsApp

Le bot WhatsApp remplace le bot Telegram au démarrage (choix du porteur du projet). Le bot Telegram reste dans le code
(`docs/TELEGRAM.md`). Les deux utilisent la même logique de commandes et les mêmes contrôles.

Le bot est un client de l'API : il ne lit ni la base ni l'index, et l'API vérifie les droits à chaque requête. Le numéro
WhatsApp est relié à un compte MaintiDoc par un code à usage unique (10 minutes) ; aucun mot de passe ne passe par
WhatsApp. Seuls les 4 derniers chiffres du numéro sont écrits dans le journal d'accès.

Il utilise l'API officielle de Meta (WhatsApp Business Cloud API). Les outils qui pilotent WhatsApp Web ne sont pas
utilisés : ils sont interdits par les conditions de WhatsApp.

## Fonctionnement

```
Téléphone ──WhatsApp──▶ Meta ──POST signé──▶ webhook du bot (:8004/webhook) ──▶ API MaintiDoc (:8002)
          ◀───────────── Meta ◀──API Graph── réponse du bot
```

- Meta signe chaque notification (`X-Hub-Signature-256`, HMAC-SHA256 avec la clé secrète de l'application). Une
  notification sans signature valide est refusée (403) et n'est pas traitée.
- Le bot acquitte tout de suite, puis répond en arrière-plan (une réponse de Qwen3 prend environ une minute). Les
  messages d'un même numéro sont traités dans l'ordre ; une notification renvoyée par Meta n'est traitée qu'une fois.
- Photo : 10 Mo au plus, images uniquement, refusée avant le téléchargement sinon.
- Réponses longues : découpées en messages de 4 000 caractères.

## Commandes

| Message | Effet |
|---|---|
| `/start <code>` | lie ce numéro au compte MaintiDoc qui a généré le code |
| une question, ou `/ask <question>` | réponse sourcée (manuel, page) |
| une photo, avec une légende facultative | analyse Qwen2.5-VL puis recherche documentaire |
| `/history PMP-101` | historique de l'équipement (serveur MCP) |
| `/tickets` | tickets ouverts de votre périmètre |
| `/create_ticket PMP-101 \| titre \| description` | prépare un BROUILLON |
| `/submit [id]` | soumet la proposition à un responsable |
| `/approve <id>` puis `/approve <id> <empreinte>` | responsable : valide le contenu exact affiché |
| `/refuse <id> <motif>` | responsable : refus motivé |
| `/cancel`, `/unlink` | annule l'action en attente ; délie ce numéro |

## Essayer sans compte Meta

1. Définir `BOT_SERVICE_TOKEN` (24 caractères ou plus) dans `.env`, puis relancer l'API : `docker.exe compose up -d api`.
2. Lancer le mode test : `.venv\Scripts\python -m src.bot.whatsapp_bot --console`.
3. Dans Streamlit, page « État du système », générer un code, puis taper `/start <code>`.
4. Poser une question directement, ou essayer `/history PMP-101`, `/tickets`, `/photo <fichier> <question>`.

`--user <numéro>` simule un autre numéro, par exemple celui d'un responsable.

## Mettre en service sur WhatsApp

1. Sur https://developers.facebook.com : créer une application de type « Business », puis ajouter le produit
   **WhatsApp**. Meta fournit un numéro de test et permet d'ajouter jusqu'à 5 numéros destinataires (le vôtre).
2. Dans **WhatsApp > Configuration de l'API**, relever :
   - l'**identifiant du numéro de téléphone** → `WHATSAPP_PHONE_NUMBER_ID` ;
   - le **jeton d'accès** → `WHATSAPP_ACCESS_TOKEN` (le jeton temporaire expire après 24 h ; pour durer, créer un
     utilisateur système avec la permission `whatsapp_business_messaging`).
3. Dans **Paramètres de l'application > Général**, relever la **clé secrète** → `WHATSAPP_APP_SECRET`.
4. Choisir un jeton de vérification (24 caractères aléatoires ou plus) → `WHATSAPP_VERIFY_TOKEN`.
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`
5. Mettre ces valeurs dans `.env` (jamais dans Git), puis démarrer : `docker.exe compose --profile bot up -d bot`.
   Contrôle : http://localhost:8004/health.
6. Meta doit joindre le webhook en HTTPS. Sur un poste de travail, ouvrir un tunnel vers le port 8004, par exemple
   `cloudflared tunnel --url http://localhost:8004` ou `ngrok http 8004`, et noter l'adresse `https://…` affichée.
7. Dans **WhatsApp > Configuration > Webhook** : URL de rappel `https://…/webhook`, jeton de vérification = celui de
   l'étape 4, puis **Vérifier et enregistrer**. S'abonner au champ **messages**.
8. Depuis votre téléphone, écrire au numéro de test : `/start <code>`, une question, une photo avec légende,
   `/create_ticket`, `/submit`, puis `/approve` avec un compte responsable. Vérifier aussi qu'un numéro non lié est
   refusé.

## Ce qui a été testé

`tests/test_whatsapp_bot.py` (15 tests) : signature et vérification du webhook, liaison des numéros, questions,
historique, tickets, droits, doublons, photos trop grandes ou non images, erreurs internes masquées, découpage des
réponses, impossibilité de lire un fichier du serveur, identités refusées par l'API. Les commandes passent par l'API
réelle ; seuls les serveurs de Meta sont simulés.

**Non testé : l'échange avec les serveurs de Meta**, faute de compte et d'adresse HTTPS publique. L'étape 8 est la
validation qui reste à faire.
