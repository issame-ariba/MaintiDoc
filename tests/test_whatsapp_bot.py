"""Bot WhatsApp : webhook signé, liaison des comptes, commandes contre l'API FastAPI RÉELLE (ASGI en processus),
PostgreSQL et serveur MCP réels. Seuls les serveurs de Meta sont simulés (faux API Graph qui enregistre les envois).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.bot.telegram_bot import ApiClient, MaintiDocBot
from src.bot.whatsapp_bot import WhatsAppBot, WhatsAppClient, create_app, parse_messages, verify_signature
from tests.test_api import client, fake_llm  # noqa: F401  (fixtures)

SERVICE_TOKEN = "pytest-bot-service-token-0123456789"
APP_SECRET, VERIFY = "pytest-meta-app-secret", "pytest-verify-token"
WA_TECH, WA_RESP, WA_STRANGER = "33600900001", "33600900002", "33600900099"


class FakeGraph:
    """Faux API Graph : messages envoyés, et une photo téléchargeable."""

    def __init__(self, image: bytes = b"", size: int | None = None, mime: str = "image/jpeg"):
        self.sent: list[tuple[str, str]] = []
        self.image, self.size, self.mime, self.downloads = image, size, mime, 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/messages"):
            body = json.loads(request.content)
            self.sent.append((body["to"], body["text"]["body"]))
            return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})
        if request.url.path.endswith("/media-1"):
            return httpx.Response(200, json={"url": "https://lookaside.example/media-1", "mime_type": self.mime,
                                             "file_size": self.size if self.size is not None else len(self.image)})
        if request.url.host == "lookaside.example":
            self.downloads += 1
            return httpx.Response(200, content=self.image)
        return httpx.Response(404)

    def client(self) -> WhatsAppClient:
        return WhatsAppClient(token="t", phone_number_id="123", transport=httpx.MockTransport(self.handler))


@pytest.fixture(scope="module")
def logic(users, mcp_http):
    from src.api import auth
    from src.api.app import app

    auth.init_tables()                       # migration additive (faite par l'API à son démarrage)
    mp = pytest.MonkeyPatch()
    mp.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    lg = MaintiDocBot(ApiClient(base_url="http://api", service_token=SERVICE_TOKEN, user_header="X-Whatsapp-User-Id",
                                transport=httpx.ASGITransport(app=app)), channel="whatsapp")
    for wa, key in ((WA_TECH, "tech"), (WA_RESP, "resp")):
        code, _ = auth.create_link_code(users[key])
        assert "Compte lié" in asyncio.run(lg.start(int(wa), code))
    yield lg
    from src.database.connection import get_connection

    with get_connection() as conn:
        conn.execute("DELETE FROM whatsapp_links WHERE whatsapp_id = ANY(%s)", ([WA_TECH, WA_RESP, WA_STRANGER],))
        conn.commit()
    mp.undo()


def _msg(sender, text=None, mid="wamid.1", image=None):
    m = {"from": sender, "id": mid, "type": "image" if image else "text"}
    m.update({"image": image} if image else {"text": {"body": text}})
    return {"object": "whatsapp_business_account",
            "entry": [{"changes": [{"field": "messages", "value": {"messages": [m]}}]}]}


def _say(logic, sender, text, mid="wamid.x"):
    graph = FakeGraph()
    bot = WhatsAppBot(logic, graph.client())
    for m in parse_messages(_msg(sender, text, mid)):
        asyncio.run(bot.handle(m))
    return graph.sent


def _sign(body: bytes) -> str:
    return "sha256=" + hmac.new(APP_SECRET.encode(), body, hashlib.sha256).hexdigest()


def test_signature_is_checked():
    body = b'{"a":1}'
    assert verify_signature(body, _sign(body), APP_SECRET)
    assert not verify_signature(body, _sign(b'{"a":2}'), APP_SECRET)
    assert not verify_signature(body, None, APP_SECRET) and not verify_signature(body, _sign(body), "")


def test_webhook_verification_and_unsigned_notifications_are_refused():
    graph = FakeGraph()
    client = TestClient(create_app(WhatsAppBot(MaintiDocBot(channel="whatsapp"), graph.client()), APP_SECRET, VERIFY))
    ok = client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": VERIFY, "hub.challenge": "42"})
    assert ok.status_code == 200 and ok.text == "42"
    assert client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "faux",
                                          "hub.challenge": "42"}).status_code == 403
    body = json.dumps(_msg(WA_TECH, "/tickets")).encode()
    assert client.post("/webhook", content=body, headers={"X-Hub-Signature-256": "sha256=00"}).status_code == 403
    assert client.post("/webhook", content=body).status_code == 403
    assert graph.sent == []                                   # rien n'a été traité


def test_signed_notification_is_acknowledged_then_answered(logic):
    graph = FakeGraph()
    bot = WhatsAppBot(logic, graph.client())
    body = json.dumps(_msg(WA_TECH, "/tickets", mid="wamid.signed")).encode()
    with TestClient(create_app(bot, APP_SECRET, VERIFY)) as client:
        r = client.post("/webhook", content=body, headers={"X-Hub-Signature-256": _sign(body),
                                                            "Content-Type": "application/json"})
        assert r.status_code == 200
        for _ in range(100):                                  # traitement en arrière-plan
            if graph.sent:
                break
            client.get("/health")
            asyncio.run(asyncio.sleep(0.05))
    assert graph.sent and graph.sent[0][0] == WA_TECH


def test_status_notifications_and_invalid_senders_are_ignored():
    statuses = {"entry": [{"changes": [{"value": {"statuses": [{"id": "wamid.s", "status": "read"}]}}]}]}
    assert parse_messages(statuses) == []
    assert parse_messages(_msg("+33 6 00", "/tickets")) == []


def test_unlinked_number_and_bad_code_are_refused(logic):
    assert "non lié" in _say(logic, WA_STRANGER, "/tickets")[0][1]
    assert "invalide" in _say(logic, WA_STRANGER, "/start AAAA-BBBB-CCCC")[0][1]


def test_plain_text_is_a_sourced_question(logic, fake_llm):  # noqa: F811
    sent = _say(logic, WA_TECH, "Maintenance préventive d'une pompe centrifuge Grundfos ?")
    assert len(sent) == 1 and "Grundfos p." in sent[0][1]


def test_history_and_permissions_go_through_the_api(logic):
    assert _say(logic, WA_TECH, "/history pmp-101")[0][1].startswith("📋 Historique PMP-101")
    assert "⛔" in _say(logic, WA_TECH, "/history CMP-205")[0][1]                  # hors périmètre
    assert "réservée au rôle responsable" in _say(logic, WA_TECH, "/approve 1")[0][1]


def test_ticket_draft_then_submit(logic):
    out = _say(logic, WA_TECH, "/create_ticket PMP-101 | Fuite WhatsApp | Fuite au presse-étoupe")[0][1]
    assert "Brouillon #" in out
    assert "📨 Ticket #" in _say(logic, WA_TECH, "/submit")[0][1]


def test_server_files_cannot_be_read_from_whatsapp(logic):
    for text in ("/photo C:/Windows/win.ini", "/photo .env question"):
        assert _say(logic, WA_TECH, text)[0][1].startswith("Commande inconnue")


def test_duplicate_notifications_are_answered_once(logic):
    graph = FakeGraph()
    bot = WhatsAppBot(logic, graph.client())
    for _ in range(2):
        for m in parse_messages(_msg(WA_TECH, "/tickets", mid="wamid.dup")):
            asyncio.run(bot.handle(m))
    assert len(graph.sent) == 1


def test_oversized_or_non_image_media_is_refused_without_download(logic):
    for graph in (FakeGraph(b"x", size=11 * 1024 * 1024), FakeGraph(b"x", mime="application/pdf")):
        bot = WhatsAppBot(logic, graph.client())
        for m in parse_messages(_msg(WA_TECH, mid=f"wamid.big{graph.mime}", image={"id": "media-1"})):
            asyncio.run(bot.handle(m))
        assert graph.downloads == 0 and "⛔" in graph.sent[-1][1]


def test_unexpected_error_is_reported_without_details(logic, monkeypatch):
    async def boom(*_):
        raise RuntimeError("secret interne")

    monkeypatch.setattr(logic, "tickets", boom)
    out = _say(logic, WA_TECH, "/tickets", mid="wamid.boom")[0][1]
    assert "Erreur interne" in out and "secret" not in out


def test_long_answers_are_split_for_whatsapp():
    graph = FakeGraph()
    asyncio.run(graph.client().send_text(WA_TECH, "a" * 9000))
    assert [len(b) for _, b in graph.sent] == [4000, 4000, 1000]


def test_api_rejects_ambiguous_or_malformed_identities(client):
    h = {"X-Bot-Token": SERVICE_TOKEN}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
        assert client.get("/tickets", headers={**h, "X-Whatsapp-User-Id": "+33 6"}).status_code == 401
        assert client.get("/tickets", headers={**h, "X-Whatsapp-User-Id": WA_TECH,
                                               "X-Telegram-User-Id": "1"}).status_code == 401
        assert client.post("/bot/link", headers=h, json={"code": "AAAA-BBBB-CCCC"}).status_code == 422


def test_server_mode_requires_meta_settings(monkeypatch):
    from src.bot import whatsapp_bot

    monkeypatch.setenv("BOT_SERVICE_TOKEN", SERVICE_TOKEN)
    for v in ("WHATSAPP_ACCESS_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_APP_SECRET", "WHATSAPP_VERIFY_TOKEN"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(SystemExit, match="WHATSAPP_ACCESS_TOKEN"):
        whatsapp_bot.main([])
