"""
Logique commune des commandes du bot MaintiDoc, indépendante de la messagerie (aujourd'hui Discord).

Le bot est un CLIENT de l'API : il ne lit ni la base ni l'index et ne connaît aucun rôle. Chaque requête porte le
secret de service du bot (X-Bot-Token) et l'identifiant de messagerie de l'expéditeur (X-Discord-User-Id) ; l'API
retrouve le compte MaintiDoc lié et applique les permissions CÔTÉ SERVEUR.

Liaison d'un compte : dans MaintiDoc (page « État du système » ou POST /auth/bot/link-code), générer un code à
usage unique (10 min), puis envoyer au bot : /start <code>. Aucun mot de passe ne transite par la messagerie.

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
  /unlink                délier ce compte de messagerie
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
MAX_MSG = 3900                                   # réponse complète ; découpée ensuite selon la messagerie
MAX_PHOTO = 10 * 1024 * 1024
CONSOLE_USER = 1


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


@dataclass
class ApiClient:
    """Client HTTP de l'API MaintiDoc au nom d'un utilisateur de la messagerie."""

    base_url: str = API_URL
    service_token: str = field(default_factory=lambda: os.getenv("BOT_SERVICE_TOKEN", ""))
    transport: httpx.AsyncBaseTransport | None = None
    timeout: float = 600.0
    user_header: str = "X-Discord-User-Id"

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, transport=self.transport, timeout=self.timeout)

    async def call(self, user: int, method: str, path: str, **kw) -> dict:
        headers = {"X-Bot-Token": self.service_token, self.user_header: str(user)}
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
    """Action en attente par utilisateur (mémoire du processus du bot)."""

    workflow_thread: str | None = None
    ticket_id: int | None = None
    approval: dict | None = None


class MaintiDocBot:
    """Logique des commandes, indépendante de la bibliothèque Discord (testable avec l'API réelle)."""

    LABELS = {"discord": "Discord"}

    def __init__(self, api: ApiClient | None = None, channel: str = "discord"):
        self.api = api or ApiClient()
        self.channel, self.label = channel, self.LABELS[channel]
        self.pending: dict[int, Pending] = {}

    def _p(self, user: int) -> Pending:
        return self.pending.setdefault(user, Pending())

    def _err(self, exc: ApiError) -> str:
        if exc.status == 403 and "non lié" in str(exc):
            return (f"🔒 Compte {self.label} non lié. Dans MaintiDoc, page « État du système », générez un code puis "
                    "envoyez /start <code>.")
        return f"⛔ {exc}" if exc.status in (400, 403, 404, 409, 422) else f"⚠️ Erreur serveur ({exc.status}) : {exc}"

    # ------------------------------------------------------------------ commandes
    async def start(self, user: int, args: str) -> str:
        if args.strip():
            try:
                r = await self.api.call(user, "POST", "/bot/link",
                                        json={"code": args.strip(), f"{self.channel}_user_id": str(user)})
                return f"✅ Compte lié : {r['email']} (rôle {r['role']}). Tapez /ask suivi de votre question."
            except ApiError as exc:
                return self._err(exc)
        return ("MaintiDoc — assistant documentaire de maintenance (pompes Grundfos, air comprimé Atlas Copco, "
                "roulements SKF).\n/ask, /analyze (photo), /history, /tickets, /create_ticket, /submit, /approve, "
                "/refuse, /cancel.\nMaintiDoc ne pilote aucun équipement ; un responsable humain valide les tickets.")

    async def ask(self, user: int, question: str) -> str:
        if not question.strip():
            return "Usage : /ask <question>"
        try:
            r = await self.api.call(user, "POST", "/ask", json={"question": question})
        except ApiError as exc:
            return self._err(exc)
        return self._workflow_reply(user, r)

    async def analyze(self, user: int, image: bytes, filename: str, question: str = "") -> str:
        try:
            r = await self.api.call(user, "POST", "/analyze", data={"question": question},
                                    files={"image": (filename, image, "image/jpeg")})
        except ApiError as exc:
            return self._err(exc)
        return self._workflow_reply(user, r)

    def _workflow_reply(self, user: int, r: dict) -> str:
        text = r.get("final") or "(aucune réponse)"
        if r.get("status") == "awaiting_human" and r.get("interrupt"):
            p = self._p(user)
            p.workflow_thread, p.ticket_id = r["thread_id"], r["interrupt"]["ticket_id"]
            text += (f"\n\n⏸️ Proposition #{p.ticket_id} en attente de VOTRE décision : /submit pour la soumettre "
                     "à un responsable, /cancel pour l'annuler (sinon elle reste en brouillon).")
        return text[:MAX_MSG]

    async def history(self, user: int, equipment: str) -> str:
        eq = equipment.strip().upper()
        if not eq:
            return "Usage : /history <équipement>  (ex. /history PMP-101)"
        try:
            r = await self.api.call(user, "GET", f"/history/{eq}")
        except ApiError as exc:
            return self._err(exc)
        items = r.get("interventions", [])
        lines = [f"📋 Historique {eq} (serveur MCP) — {len(items)} intervention(s)"]
        lines += [f"• {i['date']} — {i['symptome']} → {i['action']} ({i.get('statut', '')})" for i in items[:10]]
        return "\n".join(lines)[:MAX_MSG]

    async def tickets(self, user: int) -> str:
        try:
            r = await self.api.call(user, "GET", "/tickets")
        except ApiError as exc:
            return self._err(exc)
        items = [t for t in r["tickets"] if t["status"] in OPEN]
        if not items:
            return "Aucun ticket ouvert dans votre périmètre."
        return "\n".join(f"#{t['id']} {t['equipment_id']} — {t['title']} [{t['status_label']}]"
                         for t in items[:20])[:MAX_MSG]

    async def create_ticket(self, user: int, args: str) -> str:
        parts = [x.strip() for x in args.split("|")]
        if len(parts) < 3 or not all(parts[:3]):
            return "Usage : /create_ticket <équipement> | <titre> | <description>"
        try:
            t = await self.api.call(user, "POST", "/tickets", json={
                "equipment_id": parts[0].upper(), "title": parts[1], "description": parts[2]})
        except ApiError as exc:
            return self._err(exc)
        self._p(user).ticket_id, self._p(user).workflow_thread = t["id"], None
        return (f"📝 Brouillon #{t['id']} créé pour {t['equipment_id']} : {t['title']}.\n"
                f"/submit pour le soumettre à un responsable, /cancel pour l'annuler.")

    async def submit(self, user: int, args: str) -> str:
        p = self._p(user)
        try:
            if not args.strip() and p.workflow_thread:            # reprise du workflow interrompu
                r = await self.api.call(user, "POST", f"/workflow/{p.workflow_thread}/resume",
                                        json={"action": "submit"})
                self.pending.pop(user, None)
                return (r.get("review") or {}).get("message", "Décision enregistrée.")
            tid = int(args) if args.strip().isdigit() else p.ticket_id
            if not tid:
                return "Aucune proposition en attente. Usage : /submit <id>"
            t = await self.api.call(user, "POST", f"/tickets/{tid}/submit")
            self.pending.pop(user, None)
            return f"📨 Ticket #{tid} : {t['status_label']}. Un responsable humain décidera."
        except ApiError as exc:
            return self._err(exc)

    async def approve(self, user: int, args: str) -> str:
        parts = args.split()
        if not parts or not parts[0].isdigit():
            return "Usage : /approve <id> puis /approve <id> <empreinte> pour valider le contenu affiché."
        tid = int(parts[0])
        try:
            if len(parts) == 1:                                    # étape 1 : afficher le contenu exact
                me = await self.api.call(user, "GET", "/auth/me")
                if me["role"] != "responsable":                    # contrôle d'ergonomie ; l'API revérifie
                    return "⛔ Validation réservée au rôle responsable."
                t = await self.api.call(user, "GET", f"/tickets/{tid}")
                self._p(user).approval = {"id": tid, "content_hash": t["content_hash"]}
                return (f"Ticket #{tid} — {t['equipment_id']} [{t['status_label']}]\n"
                        f"Titre : {t['title']}\nDescription : {t['description']}\n"
                        f"Symptômes : {t.get('symptoms') or '—'}\nDiagnostic : {t.get('diagnosis') or '—'}\n"
                        f"Action recommandée : {t.get('recommended_action') or '—'}\n"
                        f"Sources : {_sources(t)}\n\n"
                        f"Pour valider CE contenu : /approve {tid} {t['content_hash'][:8]}")[:MAX_MSG]
            pend = self._p(user).approval
            if not pend or pend["id"] != tid or not pend["content_hash"].startswith(parts[1].lower()):
                return f"⛔ Empreinte inconnue : affichez d'abord le ticket avec /approve {tid}."
            r = await self.api.call(user, "POST", f"/tickets/{tid}/validate",
                                    json={"comment": f"validé via {self.label}", "content_hash": pend["content_hash"]})
            self._p(user).approval = None
            tr = r.get("transmission") or {}
            wo = (f"Ordre de travail {tr['work_order']} créé (MCP create_ticket)." if tr.get("work_order")
                  else f"Transmission au service de maintenance en attente : {tr.get('message', '')}")
            return f"✅ Ticket #{tid} VALIDÉ. {wo}"
        except ApiError as exc:
            return self._err(exc)

    async def refuse(self, user: int, args: str) -> str:
        parts = args.split(maxsplit=1)
        if len(parts) < 2 or not parts[0].isdigit():
            return "Usage : /refuse <id> <motif>"
        try:
            t = await self.api.call(user, "GET", f"/tickets/{parts[0]}")
            await self.api.call(user, "POST", f"/tickets/{parts[0]}/refuse",
                                json={"comment": parts[1], "content_hash": t["content_hash"]})
            return f"Ticket #{parts[0]} REFUSÉ (motif : {parts[1]})."
        except ApiError as exc:
            return self._err(exc)

    async def cancel(self, user: int) -> str:
        p = self.pending.pop(user, None)
        if not p or not (p.workflow_thread or p.ticket_id or p.approval):
            return "Aucune action en attente."
        try:
            if p.workflow_thread:
                r = await self.api.call(user, "POST", f"/workflow/{p.workflow_thread}/resume", json={"action": "cancel"})
                return (r.get("review") or {}).get("message", "Proposition annulée.")
            if p.ticket_id:
                await self.api.call(user, "POST", f"/tickets/{p.ticket_id}/cancel", json={"comment": f"annulé via {self.label}"})
                return f"Brouillon #{p.ticket_id} annulé."
            return "Approbation abandonnée."
        except ApiError as exc:
            return self._err(exc)

    async def unlink(self, user: int) -> str:
        try:
            await self.api.call(user, "POST", "/bot/unlink")
            return f"Compte {self.label} délié."
        except ApiError as exc:
            return self._err(exc)


# ---------------------------------------------------------------------- mode test (sans messagerie)
async def console_reply(logic: MaintiDocBot, user: int, line: str) -> str:
    """Réponse du bot à une ligne saisie (mode test) : même logique et même API que Discord."""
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
