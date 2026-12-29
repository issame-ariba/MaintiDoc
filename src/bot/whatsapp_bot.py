"""
Bot WhatsApp MaintiDoc (WhatsApp Business Cloud API de Meta), relié au backend FastAPI.

Il remplace le bot Telegram au démarrage (choix du porteur du projet) ; le code Telegram reste disponible
(`python -m src.bot.telegram_bot`). Les deux partagent la même logique de commandes (`MaintiDocBot`) :
le bot est un CLIENT de l'API, qui retrouve le compte MaintiDoc lié et applique les droits CÔTÉ SERVEUR.

Fonctionnement : Meta appelle le webhook HTTPS de ce service à chaque message reçu. La requête est
authentifiée par sa signature (X-Hub-Signature-256, HMAC-SHA256 avec le secret de l'application Meta),
acquittée tout de suite, puis traitée en arrière-plan ; la réponse est envoyée par l'API Graph.

Liaison : dans MaintiDoc (page « État du système »), générer un code à usage unique (10 min), puis
envoyer au bot « /start <code> ». Aucun mot de passe ne passe par WhatsApp.

Commandes : /start [code], /ask <question> (ou une question sans commande), une photo avec légende
facultative (= question), /history <équipement>, /tickets, /create_ticket <équipement> | <titre> |
<description>, /submit [id], /approve <id> [empreinte], /refuse <id> <motif>, /cancel, /unlink.

Variables : WHATSAPP_ACCESS_TOKEN, WHATSAPP_PHONE_NUMBER_ID, WHATSAPP_APP_SECRET, WHATSAPP_VERIFY_TOKEN,
BOT_SERVICE_TOKEN (partagé avec l'API), API_URL. Mise en service : docs/WHATSAPP.md.

Lancement : python -m src.bot.whatsapp_bot            (serveur du webhook, port WHATSAPP_PORT, défaut 8001)
Mode test : python -m src.bot.whatsapp_bot --console  (mêmes commandes et mêmes droits, sans compte Meta)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import logging
import os
import re
from collections import OrderedDict

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from src.bot.telegram_bot import MAX_PHOTO, ApiClient, ApiError, MaintiDocBot, console_reply

logger = logging.getLogger("maintidoc.whatsapp")

GRAPH_URL = os.getenv("WHATSAPP_GRAPH_URL", "https://graph.facebook.com/v21.0")
MAX_TEXT = 4000                                   # limite WhatsApp : 4096 caractères par message
WA_ID = re.compile(r"\d{6,15}")
# Commandes accessibles depuis WhatsApp. « /photo <fichier> » n'existe qu'en mode test : depuis WhatsApp,
# elle permettrait de faire lire un fichier du serveur.
COMMANDS_WITH_ARGS = ("start", "ask", "history", "create_ticket", "submit", "approve", "refuse")
COMMANDS_NO_ARGS = ("tickets", "cancel", "unlink")
HELP = "Commande inconnue. Posez votre question directement, ou tapez /start pour l'aide."


def verify_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    """Signature Meta : « sha256= » + HMAC-SHA256(secret de l'application, corps brut)."""
    if not app_secret or not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(header.removeprefix("sha256="), expected)


def parse_messages(payload: dict) -> list[dict]:
    """Messages entrants d'une notification Meta (les accusés de lecture et d'envoi sont ignorés)."""
    out = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            for m in value.get("messages") or []:
                sender = str(m.get("from", ""))
                if not WA_ID.fullmatch(sender) or not m.get("id"):
                    continue
                msg = {"id": m["id"], "from": sender, "type": m.get("type")}
                if m.get("type") == "text":
                    msg["text"] = (m.get("text") or {}).get("body", "")
                elif m.get("type") == "image":
                    img = m.get("image") or {}
                    msg["media_id"], msg["caption"] = img.get("id"), img.get("caption", "")
                out.append(msg)
    return out


class WhatsAppClient:
    """Envoi des réponses et téléchargement des photos par l'API Graph de Meta."""

    def __init__(self, token: str | None = None, phone_number_id: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.token = token if token is not None else os.getenv("WHATSAPP_ACCESS_TOKEN", "")
        self.phone_number_id = phone_number_id if phone_number_id is not None else os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
        self.transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport, timeout=60,
                                 headers={"Authorization": f"Bearer {self.token}"})

    async def send_text(self, to: str, body: str) -> None:
        chunks = [body[i:i + MAX_TEXT] for i in range(0, len(body), MAX_TEXT)] or [""]
        async with self._client() as c:
            for chunk in chunks:
                r = await c.post(f"{GRAPH_URL}/{self.phone_number_id}/messages",
                                 json={"messaging_product": "whatsapp", "to": to, "type": "text",
                                       "text": {"preview_url": False, "body": chunk}})
                if r.status_code >= 400:
                    logger.error("Envoi WhatsApp refusé par Meta (%s)", r.status_code)
                    return

    async def download_media(self, media_id: str) -> bytes | None:
        """Photo jointe, ou None si elle est trop volumineuse ou n'est pas une image."""
        async with self._client() as c:
            meta = (await c.get(f"{GRAPH_URL}/{media_id}")).json()
            if int(meta.get("file_size") or 0) > MAX_PHOTO or not str(meta.get("mime_type", "")).startswith("image/"):
                return None
            r = await c.get(meta["url"])
            r.raise_for_status()
            return r.content if len(r.content) <= MAX_PHOTO else None


class WhatsAppBot:
    """Traitement des messages : une file par expéditeur pour garder l'ordre, sans doublon."""

    def __init__(self, logic: MaintiDocBot | None = None, wa: WhatsAppClient | None = None):
        self.logic = logic or MaintiDocBot(ApiClient(user_header="X-Whatsapp-User-Id"), channel="whatsapp")
        self.wa = wa or WhatsAppClient()
        self._seen: OrderedDict[str, None] = OrderedDict()    # Meta peut renvoyer la même notification
        self._locks: dict[str, asyncio.Lock] = {}

    def _first_time(self, message_id: str) -> bool:
        if message_id in self._seen:
            return False
        self._seen[message_id] = None
        if len(self._seen) > 2000:
            self._seen.popitem(last=False)
        return True

    async def reply_to(self, msg: dict) -> str:
        user = int(msg["from"])
        if msg["type"] == "image":
            if not msg.get("media_id"):
                return "⛔ Photo illisible."
            image = await self.wa.download_media(msg["media_id"])
            if image is None:
                return "⛔ Photo trop volumineuse (10 Mo maximum) ou format non pris en charge."
            await self.wa.send_text(msg["from"], "🔎 Analyse de la photo (Qwen2.5-VL + recherche documentaire)…")
            question = (msg.get("caption") or "").removeprefix("/analyze").strip()
            return await self.logic.analyze(user, image, "photo.jpg", question)
        if msg["type"] != "text":
            return "Envoyez un texte ou une photo."
        text = (msg.get("text") or "").strip()
        if not text:
            return HELP
        if not text.startswith("/"):                           # question posée directement
            return await self.logic.ask(user, text)
        name, _, args = text.partition(" ")
        name = name.removeprefix("/").lower()
        if name in COMMANDS_NO_ARGS:
            return await getattr(self.logic, name)(user)
        if name in COMMANDS_WITH_ARGS:
            return await getattr(self.logic, name)(user, args)
        if name == "analyze":
            return "Envoyez la photo avec la légende /analyze <question facultative>."
        return HELP

    async def handle(self, msg: dict) -> None:
        if not self._first_time(msg["id"]):
            return
        async with self._locks.setdefault(msg["from"], asyncio.Lock()):
            try:
                answer = await self.reply_to(msg)
            except ApiError as exc:
                answer = self.logic._err(exc)
            except Exception as exc:          # ni le message ni la trace dans la réponse ; la trace reste au journal
                logger.error("Erreur du bot WhatsApp : %s", exc.__class__.__name__, exc_info=exc)
                answer = "⚠️ Erreur interne. Réessayez ; si elle persiste, prévenez l'administrateur."
            await self.wa.send_text(msg["from"], answer)


def create_app(bot: WhatsAppBot | None = None, app_secret: str | None = None, verify_token: str | None = None):
    bot = bot or WhatsAppBot()
    app_secret = app_secret if app_secret is not None else os.getenv("WHATSAPP_APP_SECRET", "")
    verify_token = verify_token if verify_token is not None else os.getenv("WHATSAPP_VERIFY_TOKEN", "")
    tasks: set[asyncio.Task] = set()
    app = FastAPI(title="MaintiDoc — webhook WhatsApp", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.bot, app.state.tasks = bot, tasks

    @app.get("/health")
    def health():
        return {"status": "ok", "channel": "whatsapp", "configured": bool(bot.wa.token and bot.wa.phone_number_id)}

    @app.get("/webhook")
    def verify(mode: str = Query("", alias="hub.mode"), token: str = Query("", alias="hub.verify_token"),
               challenge: str = Query("", alias="hub.challenge")):
        """Vérification demandée par Meta lors de l'enregistrement du webhook."""
        if mode == "subscribe" and verify_token and hmac.compare_digest(token, verify_token):
            return PlainTextResponse(challenge)
        raise HTTPException(403, "Vérification refusée.")

    @app.post("/webhook")
    async def receive(request: Request):
        body = await request.body()
        if not verify_signature(body, request.headers.get("X-Hub-Signature-256"), app_secret):
            raise HTTPException(403, "Signature invalide.")
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(400, "Corps JSON invalide.") from None
        for msg in parse_messages(payload):           # réponse immédiate à Meta ; traitement en arrière-plan
            task = asyncio.create_task(bot.handle(msg))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        return {"received": True}

    return app


async def console(user: int) -> None:
    logic = MaintiDocBot(ApiClient(user_header="X-Whatsapp-User-Id"), channel="whatsapp")
    print(f"MODE TEST WhatsApp (sans compte Meta) — numéro simulé {user}. /start <code> pour lier un compte, "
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
    parser = argparse.ArgumentParser(description="Bot WhatsApp MaintiDoc")
    parser.add_argument("--console", action="store_true", help="mode test au clavier, sans compte Meta")
    parser.add_argument("--user", type=int, default=33600000001, help="numéro WhatsApp simulé (mode test)")
    args = parser.parse_args(argv)
    if len(os.getenv("BOT_SERVICE_TOKEN", "")) < 24:
        raise SystemExit("BOT_SERVICE_TOKEN manquant ou trop court (>= 24 caractères, partagé avec l'API).")
    if args.console:
        asyncio.run(console(args.user))
        return
    missing = [v for v in ("WHATSAPP_ACCESS_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_APP_SECRET",
                           "WHATSAPP_VERIFY_TOKEN") if not os.getenv(v)]
    if missing:
        raise SystemExit(f"Variables manquantes : {', '.join(missing)} (docs/WHATSAPP.md). Sans compte Meta : --console.")
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.getenv("WHATSAPP_PORT", "8001")))


if __name__ == "__main__":
    main()
