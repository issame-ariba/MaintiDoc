"""Bot Discord : liaison des comptes, commandes et photos contre l'API FastAPI RÉELLE (ASGI en processus),
PostgreSQL et serveur MCP réels. Seul Discord est simulé (messages privés reçus et réponses envoyées).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from src.bot.discord_bot import MAX_TEXT, DiscordBot, build_client, split_message
from src.bot.core import ApiClient, MaintiDocBot
from tests.test_api import client, fake_llm  # noqa: F401  (fixtures)

SERVICE_TOKEN = "pytest-bot-service-token-0123456789"
DC_TECH, DC_RESP, DC_STRANGER = 900000000000000101, 900000000000000102, 900000000000000199


class FakeAttachment:
    def __init__(self, data: bytes = b"\xff\xd8photo", content_type: str | None = "image/jpeg", size: int | None = None):
        self.data, self.content_type = data, content_type
        self.size = len(data) if size is None else size
        self.reads = 0

    async def read(self) -> bytes:
        self.reads += 1
        return self.data


@pytest.fixture(scope="module")
def logic(users, mcp_http):
    from src.api import auth
    from src.api.app import app

    auth.init_tables()                       # migration additive (faite par l'API à son démarrage)
    mp = pytest.MonkeyPatch()
    mp.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    lg = MaintiDocBot(ApiClient(base_url="http://api", service_token=SERVICE_TOKEN, user_header="X-Discord-User-Id",
                                transport=httpx.ASGITransport(app=app)), channel="discord")
    for dc, key in ((DC_TECH, "tech"), (DC_RESP, "resp")):
        code, _ = auth.create_link_code(users[key])
        assert "Compte lié" in asyncio.run(lg.start(dc, code))
    yield lg
    from src.database.connection import get_connection

    with get_connection() as conn:
        conn.execute("DELETE FROM discord_links WHERE discord_id = ANY(%s)",
                     ([str(x) for x in (DC_TECH, DC_RESP, DC_STRANGER)],))
        conn.commit()
    mp.undo()


def _say(logic, user, text, attachments=()):
    sent: list[str] = []

    async def send(body: str) -> None:
        sent.append(body)

    asyncio.run(DiscordBot(logic).handle(user, text, list(attachments), send))
    return sent


def test_unlinked_account_and_bad_code_are_refused(logic):
    assert "Compte Discord non lié" in _say(logic, DC_STRANGER, "/tickets")[0]
    assert "invalide" in _say(logic, DC_STRANGER, "/start AAAA-BBBB-CCCC")[0]


def test_plain_text_is_a_sourced_question(logic, fake_llm):  # noqa: F811
    sent = _say(logic, DC_TECH, "Maintenance préventive d'une pompe centrifuge Grundfos ?")
    assert "Grundfos p." in "".join(sent) and all(len(s) <= MAX_TEXT for s in sent)


def test_history_and_permissions_go_through_the_api(logic):
    assert _say(logic, DC_TECH, "/history pmp-101")[0].startswith("📋 Historique PMP-101")
    assert _say(logic, DC_TECH, "!history pmp-101")[0].startswith("📋 Historique PMP-101")   # préfixe « ! »
    assert "⛔" in _say(logic, DC_TECH, "/history CMP-205")[0]                  # hors périmètre
    assert "réservée au rôle responsable" in _say(logic, DC_TECH, "/approve 1")[0]


def test_ticket_draft_submit_then_human_approval(logic):
    out = _say(logic, DC_TECH, "/create_ticket PMP-101 | Fuite Discord | Fuite au presse-étoupe")[0]
    tid = out.split("#")[1].split()[0]
    assert "📨 Ticket #" in _say(logic, DC_TECH, "/submit")[0]
    bot = DiscordBot(logic)                            # même processus : l'empreinte affichée reste en mémoire
    sent: list[str] = []

    async def send(body: str) -> None:
        sent.append(body)

    async def scenario():
        await bot.handle(DC_RESP, f"/approve {tid}", [], send)
        fingerprint = sent[-1].rsplit(" ", 1)[-1]
        await bot.handle(DC_RESP, f"/approve {tid} {fingerprint}", [], send)

    asyncio.run(scenario())
    assert "Pour valider CE contenu" in sent[0] and f"✅ Ticket #{tid} VALIDÉ" in sent[-1]


def test_server_files_cannot_be_read_from_discord(logic):
    for text in ("/photo C:/Windows/win.ini", "/photo .env question"):
        assert _say(logic, DC_TECH, text)[0].startswith("Commande inconnue")


def test_oversized_or_non_image_attachments_are_refused_without_download(logic):
    for att in (FakeAttachment(size=11 * 1024 * 1024), FakeAttachment(b"%PDF", content_type="application/pdf")):
        assert "⛔" in _say(logic, DC_TECH, "", [att])[-1] and att.reads == 0


def test_photo_is_analysed_through_the_api(logic, monkeypatch):
    seen = {}

    async def analyze(user, image, filename, question=""):
        seen.update(user=user, image=image, question=question)
        return "diagnostic"

    monkeypatch.setattr(logic, "analyze", analyze)
    sent = _say(logic, DC_TECH, "/analyze fuite ?", [FakeAttachment()])
    assert sent[0].startswith("🔎") and sent[-1] == "diagnostic"
    assert seen == {"user": DC_TECH, "image": b"\xff\xd8photo", "question": "fuite ?"}


def test_unexpected_error_is_reported_without_details(logic, monkeypatch):
    async def boom(*_):
        raise RuntimeError("secret interne")

    monkeypatch.setattr(logic, "tickets", boom)
    out = _say(logic, DC_TECH, "/tickets")[0]
    assert "Erreur interne" in out and "secret" not in out


def test_unlink_then_refused(logic, users):
    from src.api import auth

    code, _ = auth.create_link_code(users["tech"])
    assert "Compte lié" in _say(logic, DC_STRANGER, f"/start {code}")[0]
    assert "Compte Discord délié" in _say(logic, DC_STRANGER, "/unlink")[0]
    assert "non lié" in _say(logic, DC_STRANGER, "/tickets")[0]


def test_long_answers_are_split_for_discord():
    parts = split_message(("ligne\n" * 500) + "a" * 4500)
    assert all(len(p) <= MAX_TEXT for p in parts) and "".join(parts).count("ligne") == 500
    assert sum(len(p) for p in parts if set(p) == {"a"}) == 4500


def test_api_rejects_ambiguous_or_malformed_discord_identities(client):  # noqa: F811
    h = {"X-Bot-Token": SERVICE_TOKEN}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
        assert client.get("/tickets", headers={**h, "X-Discord-User-Id": "abc"}).status_code == 401
        assert client.get("/tickets", headers=h).status_code == 401               # aucun compte indiqué
        for old in ("X-Telegram-User-Id", "X-Whatsapp-User-Id"):                  # anciens bots retirés
            assert client.get("/tickets", headers={**h, old: "33600900001"}).status_code == 401
        assert client.post("/bot/link", headers=h, json={"code": "AAAA-BBBB-CCCC", "discord_user_id": "1"}).status_code == 422
        assert client.post("/bot/link", headers=h, json={"code": "AAAA-BBBB-CCCC", "telegram_user_id": 1}).status_code == 422


def test_client_answers_private_messages_only():
    client = build_client(DiscordBot(MaintiDocBot(channel="discord")))
    assert client.intents.dm_messages and not client.intents.guild_messages
    assert not client.intents.message_content            # aucune intention privilégiée à activer


class FakeChannel:
    def __init__(self):
        self.sent: list[str] = []

    def typing(self):
        return _Typing()

    async def send(self, body: str) -> None:
        self.sent.append(body)


class _Typing:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _discord_message(author_id, content, guild=None, bot=False):
    channel = FakeChannel()
    msg = SimpleNamespace(author=SimpleNamespace(id=author_id, bot=bot), content=content, attachments=[],
                          guild=guild, channel=channel)
    return msg, channel


def test_client_handler_answers_private_messages_and_ignores_servers_and_bots(logic):
    client = build_client(DiscordBot(logic))
    private, ch = _discord_message(DC_TECH, "/history PMP-101")
    asyncio.run(client.on_message(private))
    assert ch.sent and ch.sent[0].startswith("📋 Historique PMP-101")
    for msg, ch in (_discord_message(DC_TECH, "/tickets", guild=SimpleNamespace(id=1)),
                    _discord_message(DC_TECH, "/tickets", bot=True)):
        asyncio.run(client.on_message(msg))
        assert ch.sent == []


class FlakyChannel(FakeChannel):
    """Coupure réseau : l'indicateur « écrit… » échoue, le premier envoi aussi."""

    def __init__(self):
        super().__init__()
        self.failures = 1

    def typing(self):
        class Broken:
            async def __aenter__(self):
                raise OSError("Temporary failure in name resolution")

            async def __aexit__(self, *exc):
                return False
        return Broken()

    async def send(self, body: str) -> None:
        if self.failures:
            self.failures -= 1
            raise OSError("Temporary failure in name resolution")
        self.sent.append(body)


def test_short_network_outage_does_not_lose_the_message(logic, monkeypatch):
    from src.bot import discord_bot

    monkeypatch.setattr(discord_bot, "RETRY_DELAYS", (0, 0, 0))
    client = build_client(DiscordBot(logic))
    msg, _ = _discord_message(DC_TECH, "/history PMP-101")
    msg.channel = FlakyChannel()
    asyncio.run(client.on_message(msg))
    assert msg.channel.sent and msg.channel.sent[0].startswith("📋 Historique PMP-101")
