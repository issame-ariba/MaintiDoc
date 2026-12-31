"""
Bot Discord MaintiDoc, relié au backend FastAPI.

C'est le seul bot de messagerie du projet (la feuille de route laisse le choix entre Telegram et Discord). Il est
un CLIENT de l'API : la logique des commandes (`src/bot/core.py`) retrouve le compte MaintiDoc lié et l'API
applique les droits CÔTÉ SERVEUR.

Fonctionnement : le bot ouvre lui-même une connexion sortante vers Discord (passerelle WebSocket) ; il n'a besoin
ni d'adresse publique, ni de tunnel, ni de port ouvert. Il ne répond qu'en MESSAGE PRIVÉ : dans un salon de
serveur, tickets et historiques seraient lisibles par tous.

Liaison : dans MaintiDoc (page « État du système »), générer un code à usage unique (10 min), puis envoyer au bot,
en message privé, « /start <code> ». Aucun mot de passe ne passe par Discord.

Commandes : /start [code], /ask <question> (ou une question sans commande), une photo avec légende facultative
(= question), /history <équipement>, /tickets, /create_ticket <équipement> | <titre> | <description>,
/submit [id], /approve <id> [empreinte], /refuse <id> <motif>, /cancel, /unlink.

Variables : DISCORD_BOT_TOKEN, BOT_SERVICE_TOKEN (partagé avec l'API), API_URL. Mise en service : docs/DISCORD.md.

Lancement : python -m src.bot.discord_bot
Mode test : python -m src.bot.discord_bot --console  (mêmes commandes et mêmes droits, sans compte Discord)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import Awaitable, Callable, Protocol

from src.bot.core import MAX_PHOTO, ApiClient, ApiError, MaintiDocBot, console_reply

logger = logging.getLogger("maintidoc.discord")

MAX_TEXT = 2000                                   # limite Discord : 2000 caractères par message
# « /photo <fichier> » n'existe qu'en mode test : depuis Discord, elle permettrait de lire un fichier du serveur.
COMMANDS_WITH_ARGS = ("start", "ask", "history", "create_ticket", "submit", "approve", "refuse")
COMMANDS_NO_ARGS = ("tickets", "cancel", "unlink")
HELP = "Commande inconnue. Posez votre question directement, ou tapez /start pour l'aide."
ERROR = "⚠️ Erreur interne. Réessayez ; si elle persiste, prévenez l'administrateur."


class Attachment(Protocol):
    """Pièce jointe Discord (discord.Attachment) : seuls ces attributs sont utilisés."""

    size: int
    content_type: str | None

    async def read(self) -> bytes: ...


def split_message(text: str) -> list[str]:
    """Découpe en messages de 2000 caractères au plus, de préférence à un saut de ligne."""
    chunks, text = [], text or "(aucune réponse)"
    while len(text) > MAX_TEXT:
        cut = text.rfind("\n", MAX_TEXT // 2, MAX_TEXT)
        cut = cut if cut > 0 else MAX_TEXT
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return chunks + [text]


class DiscordBot:
    """Traitement des messages privés : une file par utilisateur pour garder l'ordre des réponses."""

    def __init__(self, logic: MaintiDocBot | None = None):
        self.logic = logic or MaintiDocBot(ApiClient(user_header="X-Discord-User-Id"), channel="discord")
        self._locks: dict[int, asyncio.Lock] = {}

    async def reply_to(self, user: int, text: str, attachments: list[Attachment],
                       send: Callable[[str], Awaitable[None]]) -> str:
        text = (text or "").strip()
        images = [a for a in attachments if str(a.content_type or "").startswith("image/")]
        if attachments:
            if not images:
                return "⛔ Format non pris en charge : envoyez une photo (JPEG ou PNG)."
            if images[0].size > MAX_PHOTO:
                return "⛔ Photo trop volumineuse (10 Mo maximum)."
            image = await images[0].read()
            await send("🔎 Analyse de la photo (Qwen2.5-VL + recherche documentaire)…")
            return await self.logic.analyze(user, image, "photo.jpg", text.removeprefix("/analyze").strip())
        if not text:
            return HELP
        if text.startswith("!"):                    # « !start » = « /start », si Discord gêne la saisie d'un « / »
            text = "/" + text[1:]
        if not text.startswith("/"):                           # question posée directement
            return await self.logic.ask(user, text)
        name, _, args = text.partition(" ")
        name = name.removeprefix("/").lower()
        if name in COMMANDS_NO_ARGS:
            return await getattr(self.logic, name)(user)
        if name in COMMANDS_WITH_ARGS:
            return await getattr(self.logic, name)(user, args)
        if name == "analyze":
            return "Envoyez la photo avec le message /analyze <question facultative>."
        return HELP

    async def handle(self, user: int, text: str, attachments: list[Attachment],
                     send: Callable[[str], Awaitable[None]]) -> None:
        async with self._locks.setdefault(user, asyncio.Lock()):
            try:
                answer = await self.reply_to(user, text, attachments, send)
            except ApiError as exc:
                answer = self.logic._err(exc)
            except Exception as exc:          # ni le message ni la trace dans la réponse ; la trace reste au journal
                logger.error("Erreur du bot Discord : %s", exc.__class__.__name__, exc_info=exc)
                answer = ERROR
            for chunk in split_message(answer):
                await send(chunk)


def _network_errors() -> tuple[type[BaseException], ...]:
    import aiohttp
    import discord

    return (aiohttp.ClientError, asyncio.TimeoutError, OSError, discord.DiscordServerError)


NETWORK_ERRORS = _network_errors()
RETRY_DELAYS = (2, 5, 15)                         # coupure réseau courte : la réponse est renvoyée


async def send_with_retry(channel, body: str) -> None:
    """Envoi d'un message ; en cas de coupure réseau ou d'erreur 5xx de Discord, nouvel essai (3 au plus)."""
    for attempt, delay in enumerate((0, *RETRY_DELAYS)):
        if delay:
            await asyncio.sleep(delay)
        try:
            await channel.send(body)
            return
        except NETWORK_ERRORS as exc:
            logger.warning("Envoi Discord échoué (essai %d) : %s", attempt + 1, exc.__class__.__name__)
    logger.error("Réponse Discord non envoyée après %d essais (réseau indisponible).", len(RETRY_DELAYS) + 1)


def build_client(bot: DiscordBot):
    import discord

    intents = discord.Intents.none()
    intents.guilds = True                  # état des serveurs (nécessaire à discord.py), sans lecture des salons
    intents.dm_messages = True             # messages privés seulement : aucune intention privilégiée à activer
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready():
        invite = discord.utils.oauth_url(client.user.id, permissions=discord.Permissions.none())
        logger.info("Bot Discord connecté (%s). Lien d'invitation sur un serveur : %s", client.user, invite)

    @client.event
    async def on_message(message: discord.Message):
        if message.author.bot or message.guild is not None:  # ses propres messages, autres bots, salons publics
            return
        typing = message.channel.typing()                     # « MaintiDoc écrit… » pendant le calcul
        try:
            await typing.__aenter__()
        except NETWORK_ERRORS:                                # indicateur facultatif : la question est traitée quand même
            typing = None
        try:
            await bot.handle(message.author.id, message.content, list(message.attachments),
                             lambda body: send_with_retry(message.channel, body))
        finally:
            if typing is not None:
                try:
                    await typing.__aexit__(None, None, None)
                except NETWORK_ERRORS:
                    pass

    return client


async def console(user: int) -> None:
    logic = MaintiDocBot(ApiClient(user_header="X-Discord-User-Id"), channel="discord")
    print(f"MODE TEST Discord (sans compte Discord) — utilisateur simulé {user}. /start <code> pour lier un compte, "
          "/photo <fichier> [question] pour une photo, /quit pour sortir.")
    while True:
        try:
            line = (await asyncio.to_thread(input, "> ")).strip()
        except EOFError:
            return
        if line in ("/quit", "/exit"):
            return
        if line:
            print(await console_reply(logic, user, line if line.startswith("/") else f"/ask {line}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bot Discord MaintiDoc")
    parser.add_argument("--console", action="store_true", help="mode test au clavier, sans compte Discord")
    parser.add_argument("--user", type=int, default=100000000000000001, help="identifiant Discord simulé (mode test)")
    args = parser.parse_args(argv)
    if len(os.getenv("BOT_SERVICE_TOKEN", "")) < 24:
        raise SystemExit("BOT_SERVICE_TOKEN manquant ou trop court (>= 24 caractères, partagé avec l'API).")
    if args.console:
        asyncio.run(console(args.user))
        return
    token = os.getenv("DISCORD_BOT_TOKEN")
    if not token:
        raise SystemExit("DISCORD_BOT_TOKEN manquant (docs/DISCORD.md). Sans compte Discord : --console.")
    logging.basicConfig(level=logging.INFO)
    build_client(DiscordBot()).run(token, log_handler=None)


if __name__ == "__main__":
    main()
