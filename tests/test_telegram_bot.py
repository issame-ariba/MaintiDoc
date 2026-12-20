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
