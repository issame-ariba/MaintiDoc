# Bot Discord

Le bot Discord est le bot de messagerie de MaintiDoc (la feuille de route laisse le choix entre Telegram et Discord).
Il remplace les bots Telegram puis WhatsApp, retirés le 30/12/2026 : WhatsApp Cloud API exige un portefeuille business
vérifié par Meta, et Meta bloquait la livraison des réponses (erreur 131031 « Business Account locked »).

Le bot est un **client de l'API** : il ne lit ni la base ni l'index. Chaque requête porte le secret de service du bot
(`X-Bot-Token`) et l'identifiant Discord de l'expéditeur (`X-Discord-User-Id`). L'API retrouve le compte MaintiDoc lié
et applique les droits côté serveur.

Le bot ouvre lui-même une connexion **sortante** vers Discord : pas d'adresse publique, pas de tunnel, pas de port
ouvert. Il ne répond qu'en **message privé** ; les messages des salons de serveur sont ignorés, pour que les tickets et
historiques ne soient pas lisibles par tous. Aucune intention privilégiée (« Message Content Intent ») n'est nécessaire.

Fichiers : `src/bot/discord_bot.py` (Discord), `src/bot/core.py` (commandes, indépendantes de la messagerie).
Tests : `tests/test_discord_bot.py`, `tests/test_bot_logic.py`. Essai réel le 30/12/2026 : liaison du compte et question
posée depuis Discord, réponse reçue dans Discord.

Ollama doit tourner sur le PC : sinon le bot répond « Recherche documentaire indisponible … Network is unreachable ».

## Mise en service (gratuite, sans limite de durée)

1. **Créer l'application.** Sur <https://discord.com/developers/applications>, cliquez sur **New Application**,
   nommez-la « MaintiDoc » et acceptez les conditions.
2. **Copier le jeton du bot.** Onglet **Bot** → **Reset Token** → copiez le jeton. Collez-le dans `.env` :
   `DISCORD_BOT_TOKEN=<jeton>`. Ne le collez nulle part ailleurs (ni dans Git, ni dans une conversation). S'il fuit,
   refaites **Reset Token**.
3. **Secret de service.** `.env` doit contenir `BOT_SERVICE_TOKEN` (au moins 24 caractères aléatoires), le même pour
   l'API et le bot. Après l'avoir ajouté ou modifié, redémarrez l'API : `docker.exe compose up -d api`.
4. **Inviter le bot sur un serveur.** Pour écrire à un bot en privé, il faut partager un serveur avec lui.
   - Dans Discord, créez votre propre serveur si besoin : **+** → **Créer le mien** → **Pour moi et mes amis**.
   - Sur le portail, onglet **OAuth2** → **OAuth2 URL Generator** : cochez **bot**, aucune permission. Ouvrez l'adresse
     générée et choisissez votre serveur. Le bot écrit aussi ce lien dans son journal au démarrage.
5. **Démarrer le bot.** `docker.exe compose --profile bot up -d bot`, puis `docker.exe compose logs bot` : la ligne
   « Bot Discord connecté » confirme la connexion. Le conteneur redémarre avec Docker.
6. **Lier votre compte.** Dans MaintiDoc (Streamlit, page **État du système**), cliquez sur **Générer un code de
   liaison**. Dans Discord, cliquez sur le bot MaintiDoc dans la liste des membres du serveur → **Message**, puis
   envoyez `/start <code>` (valable 10 minutes, usage unique).
7. **Poser une question.** Écrivez-la directement, par exemple « Quels sont les intervalles de maintenance d'une pompe
   Grundfos ? ». Le bot affiche « MaintiDoc écrit… » pendant le calcul.

Si Discord ouvre le menu des commandes quand vous tapez `/`, continuez à écrire et envoyez : le message part en texte.
Le préfixe `!` marche aussi (`!start <code>`, `!tickets`).

## Commandes

| Commande | Effet |
|---|---|
| `/start <code>` | Lie le compte Discord au compte MaintiDoc qui a généré le code |
| question sans commande, ou `/ask <question>` | Réponse sourcée (workflow LangGraph) |
| photo jointe, message facultatif (`/analyze <question>`) | Analyse Qwen2.5-VL + recherche documentaire (10 Mo au plus) |
| `/history <équipement>` | Historique (serveur MCP), dans votre périmètre |
| `/tickets` | Tickets ouverts de votre périmètre |
| `/create_ticket <équipement> \| <titre> \| <description>` | Prépare un BROUILLON |
| `/submit [id]` | Soumet la proposition en attente (ou le brouillon `id`) à un responsable |
| `/approve <id>` puis `/approve <id> <empreinte>` | Responsable : affiche le contenu exact, puis valide CE contenu |
| `/refuse <id> <motif>` | Responsable : refus motivé |
| `/cancel` | Annule l'action en attente |
| `/unlink` | Délie ce compte Discord |

## Mode test sans compte Discord

`.venv\Scripts\python -m src.bot.discord_bot --console` : mêmes commandes, même API et mêmes droits, saisis au clavier
(`/photo <fichier> [question]` remplace l'envoi d'une photo ; cette commande n'existe pas depuis Discord).

## Sécurité

- Aucun mot de passe ne passe par Discord : liaison par code à usage unique, haché en base, valable 10 minutes.
- Les rôles et le périmètre machines sont vérifiés par l'API, jamais par le bot.
- Un responsable valide le contenu exact affiché (empreinte) ; si le ticket change entre-temps, la validation est refusée.
- Les erreurs inattendues ne renvoient ni le message ni la trace ; la trace reste dans le journal du conteneur.
- Les anciennes tables `telegram_links` et `whatsapp_links` ne sont plus utilisées ; elles n'ont pas été supprimées.
