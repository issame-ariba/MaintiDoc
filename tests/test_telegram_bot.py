"""Bot Telegram (étape 4) : logique des commandes contre l'API FastAPI RÉELLE (ASGI en processus),
PostgreSQL et serveur MCP réels. Seul Telegram lui-même n'est pas joint (pas de jeton de bot).

Critère de la feuille de route : un technicien reçoit une réponse sourcée, consulte un historique,
prépare un ticket ; un responsable approuve le contenu exact ; les actions non autorisées sont bloquées.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.bot.telegram_bot import ApiClient, MaintiDocBot
from tests.test_api import fake_llm  # noqa: F401  (fixture)

SERVICE_TOKEN = "pytest-bot-service-token-0123456789"
TG_TECH, TG_RESP, TG_RESP2, TG_STRANGER = 900001, 900002, 900003, 900099


@pytest.fixture(scope="module")
def bot(users, mcp_http):
    from src.api import auth
    from src.api.app import app

    mp = pytest.MonkeyPatch()
    mp.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    b = MaintiDocBot(ApiClient(base_url="http://api", service_token=SERVICE_TOKEN,
                               transport=httpx.ASGITransport(app=app)))
    for tg, key in ((TG_TECH, "tech"), (TG_RESP, "resp"), (TG_RESP2, "resp2")):
        code, _ = auth.create_link_code(users[key])                      # généré côté web
        assert "Compte lié" in asyncio.run(b.start(tg, code))
    yield b
    from src.database.connection import get_connection

    with get_connection() as conn:
        conn.execute("DELETE FROM telegram_links WHERE telegram_user_id = ANY(%s)",
                     ([TG_TECH, TG_RESP, TG_RESP2, TG_STRANGER],))
        conn.commit()
    mp.undo()


def run(coro):
    return asyncio.run(coro)


def test_unlinked_account_and_bad_codes_are_refused(bot):
    assert "non lié" in run(bot.tickets(TG_STRANGER))
    assert "invalide" in run(bot.start(TG_STRANGER, "AAAA-BBBB-CCCC"))


def test_wrong_service_token_is_rejected(bot):
    from src.api.app import app

    bad = MaintiDocBot(ApiClient(base_url="http://api", service_token="x" * 30,
                                 transport=httpx.ASGITransport(app=app)))
    assert "Erreur serveur (401)" in run(bad.tickets(TG_TECH))


def test_history_via_mcp(bot):
    out = run(bot.history(TG_TECH, "pmp-101"))
    assert out.startswith("📋 Historique PMP-101 (serveur MCP)") and "•" in out
    assert "⛔" in run(bot.history(TG_TECH, "CMP-205"))                   # hors périmètre


def test_ask_returns_sourced_answer(bot, fake_llm):  # noqa: F811
    out = run(bot.ask(TG_TECH, "Maintenance préventive d'une pompe centrifuge Grundfos ?"))
    assert "Grundfos p." in out


def test_agent_proposal_interrupt_then_submit_then_exact_content_approval(bot, fake_llm):  # noqa: F811
    out = run(bot.ask(TG_TECH, "Ouvrir un ticket pour PMP-101 : fuite au niveau de la garniture"))
    assert "⏸️ Proposition #" in out
    tid = bot.pending[TG_TECH].ticket_id
    assert "soumis" in run(bot.submit(TG_TECH, ""))
    assert "⛔" in run(bot.approve(TG_TECH, str(tid)))                    # technicien : pas de validation
    assert "⛔" in run(bot.approve(TG_TECH, f"{tid} 00000000"))
    shown = run(bot.approve(TG_RESP, str(tid)))
    h8 = shown.rsplit(" ", 1)[1]
    assert f"/approve {tid} {h8}" in shown and "Grundfos p." in shown
    assert "Empreinte inconnue" in run(bot.approve(TG_RESP, f"{tid} deadbeef"))
    done = run(bot.approve(TG_RESP, f"{tid} {h8}"))
    assert "VALIDÉ" in done and "OT-" in done


def test_approval_refused_if_content_changed_after_display(bot, users):
    from src.maintenance import tickets as tk

    out = run(bot.create_ticket(TG_TECH, "PMP-101 | Bruit palier | Bruit métallique au démarrage"))
    tid = bot.pending[TG_TECH].ticket_id
    assert "Brouillon" in out and "en_attente" not in out
    run(bot.submit(TG_TECH, ""))
    shown = run(bot.approve(TG_RESP2, str(tid)))
    h8 = shown.rsplit(" ", 1)[1]
    # le contenu change entre l'affichage et la décision (retour en brouillon puis modification)
    tk.refuse_ticket(users["resp"], tid, "à préciser")
    tk.revise_ticket(users["tech"], tid)
    tk.update_ticket(users["tech"], tid, description="Bruit métallique au démarrage, côté accouplement")
    tk.submit_ticket(users["tech"], tid)
    assert "⛔" in run(bot.approve(TG_RESP2, f"{tid} {h8}"))
    assert tk.get_ticket(users["resp"], tid)["status"] == tk.EN_ATTENTE


def test_refuse_requires_reason_and_cancel_pending(bot):
    run(bot.create_ticket(TG_TECH, "PMP-101 | Joint à vérifier | Suintement léger"))
    tid = bot.pending[TG_TECH].ticket_id
    assert "annulé" in run(bot.cancel(TG_TECH))
    assert "Usage" in run(bot.refuse(TG_RESP, str(tid)))
    assert run(bot.cancel(TG_TECH)) == "Aucune action en attente."


def test_tickets_lists_open_items(bot):
    run(bot.create_ticket(TG_TECH, "PMP-101 | Échauffement palier | Température élevée"))
    assert "PMP-101 — Échauffement palier [BROUILLON]" in run(bot.tickets(TG_TECH))
    assert "⛔" in run(bot.create_ticket(TG_TECH, "CMP-205 | Hors périmètre | refusé"))


# ---------------------------------------------------------------------- aiogram et mode test
def _feed(logic, *, text=None, chat_type="private", user=TG_TECH, photo_size=None):
    """Faire passer une vraie mise à jour Telegram dans le répartiteur aiogram, sans réseau : la session du Bot
    enregistre les messages envoyés."""
    from datetime import datetime, timezone

    from aiogram import Bot
    from aiogram.client.session.base import BaseSession
    from aiogram.types import Chat, Message, PhotoSize, Update, User

    from src.bot.telegram_bot import build_dispatcher

    sent = []

    class Session(BaseSession):
        async def make_request(self, bot, method, timeout=None):
            sent.append(method.text)
            return Message(message_id=2, date=datetime.now(timezone.utc), chat=Chat(id=1, type="private"))

        async def stream_content(self, *a, **k):
            yield b""

        async def close(self):
            pass

    photo = [PhotoSize(file_id="f", file_unique_id="u", width=9, height=9, file_size=photo_size)] if photo_size else None
    msg = Message(message_id=1, date=datetime.now(timezone.utc), chat=Chat(id=1, type=chat_type), text=text,
                  photo=photo, from_user=User(id=user, is_bot=False, first_name="t"))
    fake = Bot("123456:TEST-token-non-valide", session=Session())
    asyncio.run(build_dispatcher(logic).feed_update(fake, Update(update_id=1, message=msg)))
    return sent


def test_dispatcher_routes_commands_to_the_real_api(bot):
    assert "MaintiDoc" in _feed(bot, text="/start")[0]
    assert _feed(bot, text="/history PMP-101")[0].startswith("📋 Historique PMP-101")
    assert "non lié" in _feed(bot, text="/tickets", user=TG_STRANGER)[0]
    assert "Commande inconnue" in _feed(bot, text="bonjour")[0]


def test_dispatcher_ignores_groups_and_oversized_photos(bot):
    assert _feed(bot, text="/tickets", chat_type="group") == []
    assert "trop volumineuse" in _feed(bot, photo_size=20 * 1024 * 1024)[0]


def test_unexpected_error_is_reported_without_details(bot, monkeypatch):
    async def boom(*_):
        raise RuntimeError("secret interne")

    monkeypatch.setattr(bot, "history", boom)
    reply = _feed(bot, text="/history PMP-101")[0]
    assert "Erreur interne" in reply and "secret" not in reply


def test_unreachable_api_gives_a_clear_message():
    logic = MaintiDocBot(ApiClient(base_url="http://127.0.0.1:9", service_token=SERVICE_TOKEN, timeout=3))
    assert "injoignable" in run(logic.tickets(TG_TECH))


def test_console_mode_uses_the_same_logic_without_a_telegram_token(bot, tmp_path):
    from src.bot.telegram_bot import console_reply

    assert run(console_reply(bot, TG_TECH, "/history PMP-101")).startswith("📋 Historique PMP-101")
    assert "non lié" in run(console_reply(bot, TG_STRANGER, "/tickets"))
    assert "réservée au rôle responsable" in run(console_reply(bot, TG_TECH, "/approve 1"))
    assert "Usage : /photo" in run(console_reply(bot, TG_TECH, f"/photo {tmp_path / 'absent.jpg'}"))
    assert "Commande inconnue" in run(console_reply(bot, TG_TECH, "bonjour"))


def test_start_requires_tokens_from_the_environment(monkeypatch):
    from src.bot import telegram_bot as tb

    monkeypatch.setenv("BOT_SERVICE_TOKEN", "")
    with pytest.raises(SystemExit, match="BOT_SERVICE_TOKEN"):
        run(tb.main(["--console"]))
    monkeypatch.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="TELEGRAM_BOT_TOKEN"):
        run(tb.main([]))
