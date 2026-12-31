"""Bot de messagerie (étape 4) : logique commune des commandes (src/bot/core.py) contre l'API FastAPI RÉELLE
(ASGI en processus), PostgreSQL et serveur MCP réels. La partie propre à Discord est dans test_discord_bot.py.

Critère de la feuille de route : un technicien reçoit une réponse sourcée, consulte un historique,
prépare un ticket ; un responsable approuve le contenu exact ; les actions non autorisées sont bloquées.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.bot.core import ApiClient, MaintiDocBot
from tests.test_api import fake_llm  # noqa: F401  (fixture)

SERVICE_TOKEN = "pytest-bot-service-token-0123456789"
U_TECH, U_RESP, U_RESP2, U_STRANGER = 900000000000000001, 900000000000000002, 900000000000000003, 900000000000000099


@pytest.fixture(scope="module")
def bot(users, mcp_http):
    from src.api import auth
    from src.api.app import app

    auth.init_tables()                       # migration additive (faite par l'API à son démarrage)
    mp = pytest.MonkeyPatch()
    mp.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    b = MaintiDocBot(ApiClient(base_url="http://api", service_token=SERVICE_TOKEN,
                               transport=httpx.ASGITransport(app=app)))
    for tg, key in ((U_TECH, "tech"), (U_RESP, "resp"), (U_RESP2, "resp2")):
        code, _ = auth.create_link_code(users[key])                      # généré côté web
        assert "Compte lié" in asyncio.run(b.start(tg, code))
    yield b
    from src.database.connection import get_connection

    with get_connection() as conn:
        conn.execute("DELETE FROM discord_links WHERE discord_id = ANY(%s)",
                     ([str(x) for x in (U_TECH, U_RESP, U_RESP2, U_STRANGER)],))
        conn.commit()
    mp.undo()


def run(coro):
    return asyncio.run(coro)


def test_unlinked_account_and_bad_codes_are_refused(bot):
    assert "non lié" in run(bot.tickets(U_STRANGER))
    assert "invalide" in run(bot.start(U_STRANGER, "AAAA-BBBB-CCCC"))


def test_wrong_service_token_is_rejected(bot):
    from src.api.app import app

    bad = MaintiDocBot(ApiClient(base_url="http://api", service_token="x" * 30,
                                 transport=httpx.ASGITransport(app=app)))
    assert "Erreur serveur (401)" in run(bad.tickets(U_TECH))


def test_history_via_mcp(bot):
    out = run(bot.history(U_TECH, "pmp-101"))
    assert out.startswith("📋 Historique PMP-101 (serveur MCP)") and "•" in out
    assert "⛔" in run(bot.history(U_TECH, "CMP-205"))                   # hors périmètre


def test_ask_returns_sourced_answer(bot, fake_llm):  # noqa: F811
    out = run(bot.ask(U_TECH, "Maintenance préventive d'une pompe centrifuge Grundfos ?"))
    assert "Grundfos p." in out


def test_agent_proposal_interrupt_then_submit_then_exact_content_approval(bot, fake_llm):  # noqa: F811
    out = run(bot.ask(U_TECH, "Ouvrir un ticket pour PMP-101 : fuite au niveau de la garniture"))
    assert "⏸️ Proposition #" in out
    tid = bot.pending[U_TECH].ticket_id
    assert "soumis" in run(bot.submit(U_TECH, ""))
    assert "⛔" in run(bot.approve(U_TECH, str(tid)))                    # technicien : pas de validation
    assert "⛔" in run(bot.approve(U_TECH, f"{tid} 00000000"))
    shown = run(bot.approve(U_RESP, str(tid)))
    h8 = shown.rsplit(" ", 1)[1]
    assert f"/approve {tid} {h8}" in shown and "Grundfos p." in shown
    assert "Empreinte inconnue" in run(bot.approve(U_RESP, f"{tid} deadbeef"))
    done = run(bot.approve(U_RESP, f"{tid} {h8}"))
    assert "VALIDÉ" in done and "OT-" in done


def test_approval_refused_if_content_changed_after_display(bot, users):
    from src.maintenance import tickets as tk

    out = run(bot.create_ticket(U_TECH, "PMP-101 | Bruit palier | Bruit métallique au démarrage"))
    tid = bot.pending[U_TECH].ticket_id
    assert "Brouillon" in out and "en_attente" not in out
    run(bot.submit(U_TECH, ""))
    shown = run(bot.approve(U_RESP2, str(tid)))
    h8 = shown.rsplit(" ", 1)[1]
    # le contenu change entre l'affichage et la décision (retour en brouillon puis modification)
    tk.refuse_ticket(users["resp"], tid, "à préciser")
    tk.revise_ticket(users["tech"], tid)
    tk.update_ticket(users["tech"], tid, description="Bruit métallique au démarrage, côté accouplement")
    tk.submit_ticket(users["tech"], tid)
    assert "⛔" in run(bot.approve(U_RESP2, f"{tid} {h8}"))
    assert tk.get_ticket(users["resp"], tid)["status"] == tk.EN_ATTENTE


def test_refuse_requires_reason_and_cancel_pending(bot):
    run(bot.create_ticket(U_TECH, "PMP-101 | Joint à vérifier | Suintement léger"))
    tid = bot.pending[U_TECH].ticket_id
    assert "annulé" in run(bot.cancel(U_TECH))
    assert "Usage" in run(bot.refuse(U_RESP, str(tid)))
    assert run(bot.cancel(U_TECH)) == "Aucune action en attente."


def test_tickets_lists_open_items(bot):
    run(bot.create_ticket(U_TECH, "PMP-101 | Échauffement palier | Température élevée"))
    assert "PMP-101 — Échauffement palier [BROUILLON]" in run(bot.tickets(U_TECH))
    assert "⛔" in run(bot.create_ticket(U_TECH, "CMP-205 | Hors périmètre | refusé"))


def test_unreachable_api_gives_a_clear_message():
    logic = MaintiDocBot(ApiClient(base_url="http://127.0.0.1:9", service_token=SERVICE_TOKEN, timeout=3))
    assert "injoignable" in run(logic.tickets(U_TECH))


def test_console_mode_uses_the_same_logic_without_a_discord_account(bot, tmp_path):
    from src.bot.core import console_reply

    assert run(console_reply(bot, U_TECH, "/history PMP-101")).startswith("📋 Historique PMP-101")
    assert "non lié" in run(console_reply(bot, U_STRANGER, "/tickets"))
    assert "réservée au rôle responsable" in run(console_reply(bot, U_TECH, "/approve 1"))
    assert "Usage : /photo" in run(console_reply(bot, U_TECH, f"/photo {tmp_path / 'absent.jpg'}"))
    assert "Commande inconnue" in run(console_reply(bot, U_TECH, "bonjour"))


def test_start_requires_tokens_from_the_environment(monkeypatch):
    from src.bot import discord_bot

    monkeypatch.setenv("BOT_SERVICE_TOKEN", "")
    with pytest.raises(SystemExit, match="BOT_SERVICE_TOKEN"):
        discord_bot.main(["--console"])
    monkeypatch.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="DISCORD_BOT_TOKEN"):
        discord_bot.main([])
