"""
Bot Telegram MaintiDoc (feuille de route, étape 4 — L4.1) relié au backend FastAPI.

Le bot est un CLIENT de l'API : il ne lit ni la base ni l'index et ne connaît
aucun rôle. Chaque requête porte le secret de service du bot (X-Bot-Token) et
l'identifiant Telegram de l'expéditeur (X-Telegram-User-Id) ; l'API retrouve le
compte MaintiDoc lié et applique les permissions CÔTÉ SERVEUR.

Liaison d'un compte : dans MaintiDoc (page « État du système » ou POST
/auth/telegram/link-code), générer un code à usage unique (10 min), puis dans
Telegram : /start <code>. Aucun mot de passe ne transite par Telegram.

Commandes :
  /start [code]          bienvenue ; avec un code : liaison du compte
  /ask <question>        question documentaire (workflow LangGraph, réponse sourcée)
  /analyze [question]    analyse de la photo jointe (légende = question)
  /history <équipement>  historique (serveur MCP)
  /tickets               tickets ouverts de votre périmètre
  /create_ticket <équipement> | <titre> | <description>   préparer un BROUILLON
  /submit [id]           soumettre la proposition en attente (ou le brouillon id)
  /approve <id>          responsable : affiche le contenu exact et son empreinte
  /approve <id> <empreinte>   valide CE contenu (refusé s'il a changé entre-temps)
  /refuse <id> <motif>   responsable : refus motivé
  /cancel                annuler l'action en attente (proposition de l'agent, approbation)
  /unlink                délier ce compte Telegram

Variables : TELEGRAM_BOT_TOKEN (Telegram), BOT_SERVICE_TOKEN (secret partagé avec
l'API, >= 24 caractères), API_URL (défaut http://127.0.0.1:8002).

Lancement   : python -m src.bot.telegram_bot
Mode test   : python -m src.bot.telegram_bot --console [--user <identifiant>]
              mêmes commandes, même API et mêmes droits, saisies au clavier ; ni jeton Telegram ni réseau
              Telegram. « /photo <fichier> [question] » remplace l'envoi d'une photo.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx

import src.config  # noqa: F401  (charge .env)

logger = logging.getLogger("maintidoc.bot")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8002")
OPEN = ("brouillon", "en_attente_validation")
MAX_MSG = 3900                                   # limite Telegram : 4096 caractères
MAX_PHOTO = 10 * 1024 * 1024
CONSOLE_USER = 1


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


@dataclass
class ApiClient:
    """Client HTTP de l'API MaintiDoc au nom d'un utilisateur Telegram."""

    base_url: str = API_URL
    service_token: str = field(default_factory=lambda: os.getenv("BOT_SERVICE_TOKEN", ""))
    transport: httpx.AsyncBaseTransport | None = None
    timeout: float = 600.0
    user_header: str = "X-Telegram-User-Id"        # X-Whatsapp-User-Id pour le bot WhatsApp

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, transport=self.transport, timeout=self.timeout)

    async def call(self, tg_user: int, method: str, path: str, **kw) -> dict:
        headers = {"X-Bot-Token": self.service_token, self.user_header: str(tg_user)}
        try:
            async with self._client() as c:
                r = await c.request(method, path, headers=headers, **kw)
        except httpx.TimeoutException:
            raise ApiError(504, "l'API n'a pas répondu à temps, réessayez.") from None
        except httpx.HTTPError as exc:
            logger.warning("API injoignable : %s", exc.__class__.__name__)
            raise ApiError(503, "l'API MaintiDoc est injoignable.") from None
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except Exception:
                detail = r.text
            raise ApiError(r.status_code, str(detail))
        return r.json()


def _sources(ticket: dict) -> str:
    return ", ".join(f"{s.get('manufacturer') or s.get('document')} "
                     + (f"p.{s['page']}" if s.get("page") else "page non établie")
                     for s in ticket.get("sources", [])) or "—"


@dataclass
class Pending:
    """Action en attente par utilisateur Telegram (mémoire du processus du bot)."""

    workflow_thread: str | None = None
    ticket_id: int | None = None
    approval: dict | None = None


class MaintiDocBot:
    """Logique des commandes, indépendante d'aiogram (testable avec l'API réelle)."""

    LABELS = {"telegram": "Telegram", "whatsapp": "WhatsApp"}

    def __init__(self, api: ApiClient | None = None, channel: str = "telegram"):
        self.api = api or ApiClient()
        self.channel, self.label = channel, self.LABELS[channel]
        self.pending: dict[int, Pending] = {}

    def _p(self, tg: int) -> Pending:
        return self.pending.setdefault(tg, Pending())

    def _err(self, exc: ApiError) -> str:
        if exc.status == 403 and "non lié" in str(exc):
            return (f"🔒 Compte {self.label} non lié. Dans MaintiDoc, page « État du système », générez un code puis "
                    "envoyez /start <code>.")
        return f"⛔ {exc}" if exc.status in (400, 403, 404, 409, 422) else f"⚠️ Erreur serveur ({exc.status}) : {exc}"

    # ------------------------------------------------------------------ commandes
    async def start(self, tg: int, args: str) -> str:
        if args.strip():
            try:
                key = "whatsapp_user_id" if self.channel == "whatsapp" else "telegram_user_id"
                r = await self.api.call(tg, "POST", "/bot/link", json={"code": args.strip(), key: str(tg) if self.channel == "whatsapp" else tg})
                return f"✅ Compte lié : {r['email']} (rôle {r['role']}). Tapez /ask suivi de votre question."
            except ApiError as exc:
                return self._err(exc)
        return ("MaintiDoc — assistant documentaire de maintenance (pompes Grundfos, air comprimé Atlas Copco, "
                "roulements SKF).\n/ask, /analyze (photo), /history, /tickets, /create_ticket, /submit, /approve, "
                "/refuse, /cancel.\nMaintiDoc ne pilote aucun équipement ; un responsable humain valide les tickets.")

    async def ask(self, tg: int, question: str) -> str:
        if not question.strip():
            return "Usage : /ask <question>"
        try:
            r = await self.api.call(tg, "POST", "/ask", json={"question": question})
        except ApiError as exc:
            return self._err(exc)
        return self._workflow_reply(tg, r)

    async def analyze(self, tg: int, image: bytes, filename: str, question: str = "") -> str:
        try:
            r = await self.api.call(tg, "POST", "/analyze", data={"question": question},
                                    files={"image": (filename, image, "image/jpeg")})
        except ApiError as exc:
            return self._err(exc)
        return self._workflow_reply(tg, r)

    def _workflow_reply(self, tg: int, r: dict) -> str:
        text = r.get("final") or "(aucune réponse)"
        if r.get("status") == "awaiting_human" and r.get("interrupt"):
            p = self._p(tg)
            p.workflow_thread, p.ticket_id = r["thread_id"], r["interrupt"]["ticket_id"]
            text += (f"\n\n⏸️ Proposition #{p.ticket_id} en attente de VOTRE décision : /submit pour la soumettre "
                     "à un responsable, /cancel pour l'annuler (sinon elle reste en brouillon).")
        return text[:MAX_MSG]

    async def history(self, tg: int, equipment: str) -> str:
        eq = equipment.strip().upper()
        if not eq:
            return "Usage : /history <équipement>  (ex. /history PMP-101)"
        try:
            r = await self.api.call(tg, "GET", f"/history/{eq}")
        except ApiError as exc:
            return self._err(exc)
        items = r.get("interventions", [])
        lines = [f"📋 Historique {eq} (serveur MCP) — {len(items)} intervention(s)"]
        lines += [f"• {i['date']} — {i['symptome']} → {i['action']} ({i.get('statut', '')})" for i in items[:10]]
        return "\n".join(lines)[:MAX_MSG]

    async def tickets(self, tg: int) -> str:
        try:
            r = await self.api.call(tg, "GET", "/tickets")
        except ApiError as exc:
            return self._err(exc)
        items = [t for t in r["tickets"] if t["status"] in OPEN]
        if not items:
            return "Aucun ticket ouvert dans votre périmètre."
        return "\n".join(f"#{t['id']} {t['equipment_id']} — {t['title']} [{t['status_label']}]"
                         for t in items[:20])[:MAX_MSG]

    async def create_ticket(self, tg: int, args: str) -> str:
        parts = [x.strip() for x in args.split("|")]
        if len(parts) < 3 or not all(parts[:3]):
            return "Usage : /create_ticket <équipement> | <titre> | <description>"
        try:
            t = await self.api.call(tg, "POST", "/tickets", json={
                "equipment_id": parts[0].upper(), "title": parts[1], "description": parts[2]})
        except ApiError as exc:
            return self._err(exc)
        self._p(tg).ticket_id, self._p(tg).workflow_thread = t["id"], None
        return (f"📝 Brouillon #{t['id']} créé pour {t['equipment_id']} : {t['title']}.\n"
                f"/submit pour le soumettre à un responsable, /cancel pour l'annuler.")

    async def submit(self, tg: int, args: str) -> str:
        p = self._p(tg)
        try:
            if not args.strip() and p.workflow_thread:            # reprise du workflow interrompu
                r = await self.api.call(tg, "POST", f"/workflow/{p.workflow_thread}/resume",
                                        json={"action": "submit"})
                self.pending.pop(tg, None)
                return (r.get("review") or {}).get("message", "Décision enregistrée.")
            tid = int(args) if args.strip().isdigit() else p.ticket_id
            if not tid:
                return "Aucune proposition en attente. Usage : /submit <id>"
            t = await self.api.call(tg, "POST", f"/tickets/{tid}/submit")
            self.pending.pop(tg, None)
            return f"📨 Ticket #{tid} : {t['status_label']}. Un responsable humain décidera."
        except ApiError as exc:
            return self._err(exc)

    async def approve(self, tg: int, args: str) -> str:
        parts = args.split()
        if not parts or not parts[0].isdigit():
            return "Usage : /approve <id> puis /approve <id> <empreinte> pour valider le contenu affiché."
        tid = int(parts[0])
        try:
            if len(parts) == 1:                                    # étape 1 : afficher le contenu exact
                me = await self.api.call(tg, "GET", "/auth/me")
                if me["role"] != "responsable":                    # contrôle d'ergonomie ; l'API revérifie
                    return "⛔ Validation réservée au rôle responsable."
                t = await self.api.call(tg, "GET", f"/tickets/{tid}")
                self._p(tg).approval = {"id": tid, "content_hash": t["content_hash"]}
                return (f"Ticket #{tid} — {t['equipment_id']} [{t['status_label']}]\n"
                        f"Titre : {t['title']}\nDescription : {t['description']}\n"
                        f"Symptômes : {t.get('symptoms') or '—'}\nDiagnostic : {t.get('diagnosis') or '—'}\n"
                        f"Action recommandée : {t.get('recommended_action') or '—'}\n"
                        f"Sources : {_sources(t)}\n\n"
                        f"Pour valider CE contenu : /approve {tid} {t['content_hash'][:8]}")[:MAX_MSG]
            pend = self._p(tg).approval
            if not pend or pend["id"] != tid or not pend["content_hash"].startswith(parts[1].lower()):
                return f"⛔ Empreinte inconnue : affichez d'abord le ticket avec /approve {tid}."
            r = await self.api.call(tg, "POST", f"/tickets/{tid}/validate",
                                    json={"comment": f"validé via {self.label}", "content_hash": pend["content_hash"]})
            self._p(tg).approval = None
            tr = r.get("transmission") or {}
            wo = (f"Ordre de travail {tr['work_order']} créé (MCP create_ticket)." if tr.get("work_order")
                  else f"Transmission au service de maintenance en attente : {tr.get('message', '')}")
            return f"✅ Ticket #{tid} VALIDÉ. {wo}"
        except ApiError as exc:
            return self._err(exc)

    async def refuse(self, tg: int, args: str) -> str:
        parts = args.split(maxsplit=1)
        if len(parts) < 2 or not parts[0].isdigit():
            return "Usage : /refuse <id> <motif>"
        try:
            t = await self.api.call(tg, "GET", f"/tickets/{parts[0]}")
            await self.api.call(tg, "POST", f"/tickets/{parts[0]}/refuse",
                                json={"comment": parts[1], "content_hash": t["content_hash"]})
            return f"Ticket #{parts[0]} REFUSÉ (motif : {parts[1]})."
        except ApiError as exc:
            return self._err(exc)

    async def cancel(self, tg: int) -> str:
        p = self.pending.pop(tg, None)
        if not p or not (p.workflow_thread or p.ticket_id or p.approval):
            return "Aucune action en attente."
        try:
            if p.workflow_thread:
                r = await self.api.call(tg, "POST", f"/workflow/{p.workflow_thread}/resume", json={"action": "cancel"})
                return (r.get("review") or {}).get("message", "Proposition annulée.")
            if p.ticket_id:
                await self.api.call(tg, "POST", f"/tickets/{p.ticket_id}/cancel", json={"comment": f"annulé via {self.label}"})
                return f"Brouillon #{p.ticket_id} annulé."
            return "Approbation abandonnée."
        except ApiError as exc:
            return self._err(exc)

    async def unlink(self, tg: int) -> str:
        try:
            await self.api.call(tg, "POST", "/bot/unlink")
            return f"Compte {self.label} délié."
        except ApiError as exc:
            return self._err(exc)


# ---------------------------------------------------------------------- aiogram
def build_dispatcher(bot_logic: MaintiDocBot):
    from aiogram import Dispatcher, F, Router
    from aiogram.filters import Command, CommandObject
    from aiogram.types import Message

    router = Router()
    # Dans un groupe, tickets et historiques seraient lisibles par tous : conversations privées uniquement.
    router.message.filter(F.chat.type == "private")

    def _cmd(name, fn):
        @router.message(Command(name))
        async def handler(message: Message, command: CommandObject):
            await message.answer(await fn(message.from_user.id, command.args or ""))
        return handler

    _cmd("start", bot_logic.start)
    _cmd("ask", bot_logic.ask)
    _cmd("history", bot_logic.history)
    _cmd("create_ticket", bot_logic.create_ticket)
    _cmd("submit", bot_logic.submit)
    _cmd("approve", bot_logic.approve)
    _cmd("refuse", bot_logic.refuse)

    @router.message(Command("tickets"))
    async def tickets(message: Message):
        await message.answer(await bot_logic.tickets(message.from_user.id))

    @router.message(Command("cancel"))
    async def cancel(message: Message):
        await message.answer(await bot_logic.cancel(message.from_user.id))

    @router.message(Command("unlink"))
    async def unlink(message: Message):
        await message.answer(await bot_logic.unlink(message.from_user.id))

    @router.message(F.photo)
    async def photo(message: Message):
        caption = (message.caption or "").removeprefix("/analyze").strip()
        if (message.photo[-1].file_size or 0) > MAX_PHOTO:
            await message.answer("⛔ Photo trop volumineuse (10 Mo maximum).")
            return
        file = await message.bot.download(message.photo[-1])
        await message.answer("🔎 Analyse de la photo (Qwen2.5-VL + recherche documentaire)…")
        await message.answer(await bot_logic.analyze(message.from_user.id, file.read(), "photo.jpg", caption))

    @router.message(Command("analyze"))
    async def analyze_without_photo(message: Message):
        await message.answer("Envoyez la photo avec la légende /analyze <question facultative>.")

    @router.message()
    async def unknown(message: Message):
        await message.answer("Commande inconnue. Posez une question avec /ask, ou tapez /start pour l'aide.")

    @router.error()
    async def on_error(event):
        # Ni le contenu du message ni l'exception complète dans la réponse ; la trace reste dans le journal.
        logger.error("Erreur du bot : %s", event.exception.__class__.__name__, exc_info=event.exception)
        message = event.update.message
        if message:
            await message.answer("⚠️ Erreur interne. Réessayez ; si elle persiste, prévenez l'administrateur.")
        return True

    dp = Dispatcher()
    dp.include_router(router)
    return dp


# ---------------------------------------------------------------------- mode test (sans Telegram)
async def console_reply(logic: MaintiDocBot, user: int, line: str) -> str:
    """Réponse du bot à une ligne saisie : même logique et même API que Telegram."""
    name, _, args = line.strip().partition(" ")
    name = name.removeprefix("/").lower()
    if name in ("photo", "analyze"):
        path, _, question = args.partition(" ")
        file = Path(path)
        if not path or not file.is_file():
            return "Usage : /photo <fichier image> [question]"
        if file.stat().st_size > MAX_PHOTO:
            return "⛔ Photo trop volumineuse (10 Mo maximum)."
        return await logic.analyze(user, file.read_bytes(), file.name, question)
    if name in ("tickets", "cancel", "unlink"):
        return await getattr(logic, name)(user)
    if name in ("start", "ask", "history", "create_ticket", "submit", "approve", "refuse"):
        return await getattr(logic, name)(user, args)
    return "Commande inconnue. Tapez /start pour l'aide, /quit pour sortir."


async def console(user: int) -> None:
    logic = MaintiDocBot()
    print(f"MODE TEST (sans Telegram) — utilisateur simulé {user}, API {API_URL}. /start <code> pour lier un "
          "compte, /quit pour sortir.")
    while True:
        try:
            line = (await asyncio.to_thread(input, "> ")).strip()
        except EOFError:
            return
        if line in ("/quit", "/exit"):
            return
        if line:
            print(await console_reply(logic, user, line))


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bot Telegram MaintiDoc")
    parser.add_argument("--console", action="store_true", help="mode test au clavier, sans jeton Telegram")
    parser.add_argument("--user", type=int, default=CONSOLE_USER, help="identifiant Telegram simulé (mode test)")
    args = parser.parse_args(argv)
    if len(os.getenv("BOT_SERVICE_TOKEN", "")) < 24:
        raise SystemExit("BOT_SERVICE_TOKEN manquant ou trop court (>= 24 caractères, partagé avec l'API).")
    if args.console:
        return await console(args.user)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant (variable d'environnement). Sans jeton : --console.")
    from aiogram import Bot

    logging.basicConfig(level=logging.INFO)
    bot = Bot(token)
    try:
        await build_dispatcher(MaintiDocBot()).start_polling(bot)
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
