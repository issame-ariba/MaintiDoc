"""
Bot Telegram MaintiDoc (Étape 4 — Client Web, Telegram/Discord, sécurité et déploiement).

Le bot relie un identifiant de chat Telegram à une identité applicative
autorisée (email + rôle) après authentification. Chaque commande utilise
cette identité (contexte authentifié) pour appeler les services backend
(agent LangGraph, serveur MCP) — jamais d'identité libre transmise par
l'utilisateur au modèle.

Commandes :
  /start        bienvenue et instructions
  /login <email> <password>   authentifier le chat
  /ask <question>             question documentaire (agent RAG)
  /analyze                    analyser une photographie envoyée
  /history <equipment_id>     historique d'un équipement (MCP)
  /tickets                    tickets ouverts (MCP)
  /create_ticket <equipement> <titre> <description>  préparer un brouillon
  /approve <ticket_id>        confirmer un brouillon (responsable)
  /cancel                     annuler l'action en attente

Variables d'environnement :
  TELEGRAM_BOT_TOKEN : jeton du bot Telegram (obligatoire)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from aiogram import Bot, Dispatcher, F, Router, types
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import Message

from src.api.auth import authenticate_user, create_access_token
from src.agent.graph import ask_agent
from src.mcp import server as mcp_server
from src.mcp.client import compute_approval_token

logger = logging.getLogger("maintidoc.bot")

SESSIONS_FILE = Path("data/telegram_sessions.json")
SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)

# Etat en mémoire : chat_id -> {email, role, token, pending_ticket}
_sessions: dict[int, dict] = {}


def _load_sessions() -> None:
    global _sessions
    try:
        if SESSIONS_FILE.is_file():
            data = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
            _sessions = {int(k): v for k, v in data.items()}
    except Exception as exc:
        logger.warning("Impossible de charger les sessions : %s", exc)
        _sessions = {}


def _save_sessions() -> None:
    try:
        SESSIONS_FILE.write_text(
            json.dumps({str(k): v for k, v in _sessions.items()},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Impossible de sauvegarder les sessions : %s", exc)


def _require_login(chat_id: int) -> Optional[dict]:
    sess = _sessions.get(chat_id)
    if not sess or not sess.get("email"):
        return None
    return sess


# ---------------------------------------------------------------------------
# Construction du dispatcher
# ---------------------------------------------------------------------------

router = Router()


def _fmt_ticket(t: dict) -> str:
    return (
        f"#{t.get('id')} | {t.get('machine_code')} | {t.get('statut')} | "
        f"{t.get('titre')}"
    )


@router.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "👋 *Bienvenue sur MaintiDoc !*\n\n"
        "Assistant documentaire de maintenance industrielle.\n\n"
        "*Commandes :*\n"
        "/login <email> <password> — s'authentifier\n"
        "/ask <question> — question documentaire (RAG)\n"
        "/analyze — analyser une photographie (l'envoyer en même temps)\n"
        "/history <equipement> — historique d'une machine (MCP)\n"
        "/tickets — tickets ouverts (MCP)\n"
        "/create_ticket <equipement> <titre> <description> — préparer un brouillon\n"
        "/approve <ticket_id> — confirmer un brouillon (responsable)\n"
        "/cancel — annuler l'action en attente\n\n"
        "⚠️ Le système ne pilote aucune machine. Toute création de ticket "
        "nécessite une validation humaine explicite.",
        parse_mode=ParseMode.MARKDOWN,
    )


@router.message(Command("login"))
async def cmd_login(message: Message):
    args = message.text.split(maxsplit=2)
    if len(args) < 3:
        await message.answer("Usage : /login <email> <password>")
        return
    email, password = args[1], args[2]
    try:
        user = await asyncio.to_thread(authenticate_user, email, password)
    except Exception as exc:
        await message.answer(f"Erreur d'authentification : {exc}")
        return
    if not user:
        await message.answer("❌ Identifiants invalides ou compte désactivé.")
        return
    token = create_access_token(
        {"sub": user["email"], "email": user["email"], "role": user["role"]}
    )
    _sessions[message.chat.id] = {
        "email": user["email"],
        "role": user["role"],
        "token": token,
    }
    _save_sessions()
    await message.answer(
        f"✅ Connecté en tant que {user['email']} (rôle : {user['role']})."
    )


@router.message(Command("ask"))
async def cmd_ask(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return
    args = message.text.split(maxsplit=1)
    if len(args) < 2:
        await message.answer("Usage : /ask <question>")
        return
    question = args[1]

    await message.answer("🔍 Recherche en cours…")
    try:
        result = await asyncio.to_thread(ask_agent, question=question)
    except Exception as exc:
        await message.answer(f"⚠️ Erreur de l'agent : {exc}")
        return

    answer = result.get("answer", "") or "(aucune réponse)"
    sources = result.get("sources", [])
    pending = result.get("pending_approvals", [])

    text = f"📄 *Réponse :*\n{answer}\n"
    if sources:
        text += "\n*Sources :*\n"
        for s in sources[:6]:
            text += f"- {s.get('pdf','?')} p.{s.get('page','?')} [{s.get('type','?')}]\n"
    if pending:
        text += "\n⏳ Un brouillon de ticket attend une validation humaine (voir /tickets)."
    await message.answer(text[:4000], parse_mode=ParseMode.MARKDOWN)


@router.message(Command("history"))
async def cmd_history(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return
    args = message.text.split(maxsplit=1)
    if len(args) < 2:
        await message.answer("Usage : /history <equipement>")
        return
    equipment_id = args[1].strip().upper()
    try:
        data = await asyncio.to_thread(
            mcp_server.get_equipment_history, equipment_id, sess["email"]
        )
    except Exception as exc:
        await message.answer(f"⚠️ Erreur : {exc}")
        return

    inters = data.get("interventions", [])
    text = f"🔧 *Historique de {equipment_id}* ({len(inters)} intervention(s))\n"
    for it in inters[:8]:
        text += (
            f"- {it.get('date','?')} | {it.get('technicien','?')} | "
            f"{it.get('symptome','?')} → {it.get('action','?')} [{it.get('statut','?')}]\n"
        )
    await message.answer(text[:4000], parse_mode=ParseMode.MARKDOWN)


@router.message(Command("tickets"))
async def cmd_tickets(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return
    try:
        data = await asyncio.to_thread(
            mcp_server.get_open_tickets, None, sess["email"]
        )
    except Exception as exc:
        await message.answer(f"⚠️ Erreur : {exc}")
        return

    tickets = data.get("tickets", [])
    if not tickets:
        await message.answer("📋 Aucun ticket ouvert dans votre périmètre.")
        return
    text = "🎫 *Tickets ouverts :*\n"
    for t in tickets[:10]:
        text += f"- {_fmt_ticket(t)}\n"
    await message.answer(text[:4000], parse_mode=ParseMode.MARKDOWN)


@router.message(Command("create_ticket"))
async def cmd_create_ticket(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return
    args = message.text.split(maxsplit=3)
    if len(args) < 4:
        await message.answer(
            "Usage : /create_ticket <equipement> <titre> <description>"
        )
        return
    equipment_id, title, description = args[1], args[2], args[3]

    await message.answer("⏳ Préparation du brouillon de ticket…")
    try:
        result = await asyncio.to_thread(
            mcp_server.create_ticket,
            equipment_id, title, description, None, sess["email"],
        )
    except Exception as exc:
        await message.answer(f"⚠️ Erreur : {exc}")
        return

    if result.get("status") == "rejected":
        await message.answer(
            f"❌ Brouillon rejeté : {result.get('reason','inconnu')}"
        )
        return
    if result.get("status") == "error":
        await message.answer(f"❌ Erreur : {result.get('reason','inconnu')}")
        return

    ticket = result.get("ticket", {})
    _sessions[message.chat.id]["pending_ticket"] = {
        "ticket_id": ticket.get("id"),
        "equipment_id": equipment_id,
        "title": title,
        "description": description,
        "content_hash": result.get("content_hash"),
    }
    _save_sessions()
    await message.answer(
        f"⏳ Brouillon #{ticket.get('id')} créé pour *{equipment_id}*.\n"
        f"Titre : {title}\n"
        f"Statut : en attente de validation humaine.\n\n"
        f"Pour confirmer : /approve {ticket.get('id')}\n"
        f"Pour annuler : /cancel",
        parse_mode=ParseMode.MARKDOWN,
    )


@router.message(Command("approve"))
async def cmd_approve(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return
    args = message.text.split(maxsplit=1)
    if len(args) < 2:
        await message.answer("Usage : /approve <ticket_id>")
        return
    try:
        ticket_id = int(args[1])
    except ValueError:
        await message.answer("Identifiant de ticket invalide.")
        return

    pending = sess.get("pending_ticket")
    if not pending or pending.get("ticket_id") != ticket_id:
        await message.answer(
            "❌ Aucun brouillon en attente correspondant à ce ticket."
        )
        return

    try:
        result = await asyncio.to_thread(
            mcp_server.confirm_ticket, ticket_id, sess["email"]
        )
    except Exception as exc:
        await message.answer(f"⚠️ Erreur de confirmation : {exc}")
        return

    if result.get("status") == "confirmed":
        _sessions[message.chat.id].pop("pending_ticket", None)
        _save_sessions()
        await message.answer(
            f"✅ Ticket #{ticket_id} confirmé par {sess['email']}."
        )
    else:
        await message.answer(
            f"❌ Échec de confirmation : {result.get('reason','inconnu')}"
        )


@router.message(Command("cancel"))
async def cmd_cancel(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return
    if sess.pop("pending_ticket", None):
        _save_sessions()
        await message.answer("❌ Action en attente annulée.")
    else:
        await message.answer("Aucune action en attente.")


# ---------------------------------------------------------------------------
# Analyse de photographie
# ---------------------------------------------------------------------------

@router.message(F.photo)
async def on_photo(message: Message):
    sess = _require_login(message.chat.id)
    if not sess:
        await message.answer("❌ Non connecté. Utilisez /login <email> <password>.")
        return

    photo = message.photo[-1]
    file = await message.bot.get_file(photo.file_id)
    download_dir = Path("data/processed/telegram")
    download_dir.mkdir(parents=True, exist_ok=True)
    dest = download_dir / f"tg_{message.chat.id}_{photo.file_unique_id}.jpg"
    await message.bot.download_file(file.file_path, destination=dest)

    await message.answer("🖼️ Analyse de l'image en cours…")
    try:
        from src.agent.tools import analyser_image_tool, image_retriever_tool

        analyse = await asyncio.to_thread(
            analyser_image_tool.invoke,
            {"chemin_image": str(dest), "question": message.caption or ""},
        )
        recherche = await asyncio.to_thread(
            image_retriever_tool.invoke,
            {"chemin_image": str(dest), "k": 4},
        )
    except Exception as exc:
        await message.answer(f"⚠️ Erreur d'analyse : {exc}")
        return

    text = f"🖼️ *Analyse de l'image :*\n{analyse}\n\n"
    text += f"*Documents visuellement proches :*\n{recherche}\n"
    await message.answer(text[:4000], parse_mode=ParseMode.MARKDOWN)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

async def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        logger.error(
            "TELEGRAM_BOT_TOKEN non défini. Le bot ne peut pas démarrer."
        )
        return
    _load_sessions()
    bot = Bot(token=token, parse_mode=ParseMode.MARKDOWN)
    dp = Dispatcher()
    dp.include_router(router)
    logger.info("Démarrage du bot Telegram MaintiDoc…")
    await dp.start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
