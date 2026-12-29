# Bot Telegram

> **Remplacé par le bot WhatsApp au démarrage** (`docs/WHATSAPP.md`), à la demande du porteur du projet. Ce bot
> reste dans le code, testé, et peut être lancé à la main : `python -m src.bot.telegram_bot`.

Le bot est un client de l'API : il ne lit ni la base ni l'index, et l'API vérifie les droits à chaque requête. Le compte
Telegram est relié à un compte MaintiDoc par un code à usage unique (10 minutes) ; aucun mot de passe ne passe par Telegram.
Le bot ne répond qu'en conversation privée.

## Essayer sans jeton Telegram

1. Définir `BOT_SERVICE_TOKEN` (24 caractères ou plus) dans `.env`, puis relancer l'API :
   `docker.exe compose up -d api`.
2. Lancer le mode test : `.venv\Scripts\python -m src.bot.telegram_bot --console`.
3. Dans Streamlit, page « État du système », générer un code, puis taper `/start <code>`.
4. Essayer `/ask Comment amorcer une pompe Grundfos CR ?`, `/history PMP-101`, `/tickets` ou `/photo <fichier> <question>`.

Le mode test utilise les mêmes commandes, la même API et les mêmes droits. `--user <n>` simule un autre utilisateur
Telegram, par exemple un responsable.

## Mettre en service sur Telegram

1. Créer le bot avec `@BotFather` et placer le jeton dans `.env` (`TELEGRAM_BOT_TOKEN`), jamais dans Git.
2. Démarrer : `docker.exe compose --profile bot up -d bot`, ou `.venv\Scripts\python -m src.bot.telegram_bot`.
3. Vérifier depuis un téléphone : `/start <code>`, `/ask`, une photo avec légende, `/create_ticket`, `/submit`, puis
   `/approve` avec un compte responsable. Vérifier aussi qu'un compte non lié est refusé.

## Ce qui a été testé

`tests/test_telegram_bot.py` : toutes les commandes contre l'API réelle, le routage des messages par aiogram, le mode
test, les erreurs et les refus. **Non testé : l'échange avec les serveurs de Telegram**, faute de jeton. L'étape 3
ci-dessus est la validation qui reste à faire.
