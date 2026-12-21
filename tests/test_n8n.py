"""Intégration n8n : signature, brouillon seulement, idempotence, file d'envoi transactionnelle.

API (ASGI) et PostgreSQL réels. Le récepteur n8n est remplacé par un petit serveur HTTP local ; le test avec un
vrai n8n est décrit dans integrations/n8n/README.md.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from src.integrations import n8n
from src.maintenance import tickets as tk
from src.security.permissions import AuthorizationError

SECRET = "pytest-n8n-secret-0123456789-0123456789"
ALERT = {"equipment_id": "PMP-101", "title": "Vibration élevée", "description": "Capteur V1 : 9,2 mm/s (seuil 7,1)",
         "priority": "haute"}


@pytest.fixture()
def receiver():
    """Récepteur HTTP réel : enregistre les requêtes, répond avec le code demandé."""
    calls, state = [], {"code": 200}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append((dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(state["code"])
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/webhook", calls, state
    srv.shutdown()


@pytest.fixture()
def configured(users, monkeypatch):
    monkeypatch.setenv("N8N_WEBHOOK_SECRET", SECRET)
    monkeypatch.setenv("N8N_ACTOR_EMAIL", users["tech"]["email"])
    monkeypatch.delenv("N8N_WEBHOOK_URL", raising=False)
    n8n.init_schema()
    from src.database.connection import get_connection

    yield
    with get_connection() as conn:
        mine = ("SELECT id FROM maintenance_tickets WHERE created_by = ANY(%s)")
        emails = [u["email"] for u in users.values()]
        conn.execute(f"DELETE FROM webhook_outbox WHERE ticket_id IN ({mine})", (emails,))
        conn.execute(f"DELETE FROM webhook_inbox WHERE ticket_id IN ({mine})", (emails,))
        conn.commit()


@pytest.fixture()
def client(configured):
    from src.api.app import app

    return TestClient(app)


def _post(client, alert, event_id=None, ts=None, signature=None):
    body = json.dumps(alert).encode()
    ts = str(ts or int(time.time()))
    return client.post("/integrations/n8n/alerts", content=body, headers={
        "Content-Type": "application/json", "X-MaintiDoc-Timestamp": ts,
        "X-MaintiDoc-Event-Id": event_id or str(uuid.uuid4()),
        "X-MaintiDoc-Signature": signature or n8n.sign(body, ts)})


def test_signed_alert_creates_only_a_draft_and_is_idempotent(client, users):
    eid = str(uuid.uuid4())
    r = _post(client, ALERT, eid)
    assert r.status_code == 201 and r.json()["status"] == tk.BROUILLON
    tid = r.json()["ticket_id"]
    ticket = tk.get_ticket(users["resp"], tid)
    assert ticket["status"] == tk.BROUILLON and ticket["origin"] == "n8n" and ticket["work_order"] is None
    again = _post(client, ALERT, eid)
    assert again.status_code == 200 and again.json() == {"ticket_id": tid, "status": tk.BROUILLON, "duplicate": True}
    assert _post(client, {**ALERT, "title": "Autre contenu"}, eid).status_code == 409


def test_unsigned_forged_and_stale_alerts_are_rejected(client):
    assert client.post("/integrations/n8n/alerts", json=ALERT).status_code == 401
    assert _post(client, ALERT, signature="sha256=" + "0" * 64).status_code == 401
    assert _post(client, ALERT, ts=int(time.time()) - 3600).status_code == 401


def test_alert_content_and_scope_are_validated(client):
    assert _post(client, {**ALERT, "equipment_id": "x"}).status_code == 422
    assert _post(client, {**ALERT, "status": "valide"}).status_code == 422       # impossible d'imposer un statut
    assert _post(client, {**ALERT, "equipment_id": "CMP-205"}).status_code == 403  # hors périmètre du compte
    assert _post(client, ALERT, event_id="court").status_code == 400


def test_inbound_disabled_without_secret(client, monkeypatch):
    body = json.dumps(ALERT).encode()
    ts = str(int(time.time()))
    sig = n8n.sign(body, ts)
    monkeypatch.setenv("N8N_WEBHOOK_SECRET", "trop-court")
    assert _post(client, ALERT, ts=ts, signature=sig).status_code == 401


def test_n8n_channel_can_neither_submit_nor_decide(configured, users):
    t = tk.create_ticket(users["tech"], "PMP-101", title="Canal n8n", description="Contrôle des droits")
    with pytest.raises(AuthorizationError):
        tk.submit_ticket({**users["tech"], "channel": "n8n"}, t["id"])
    tk.submit_ticket(users["tech"], t["id"])
    for decide in (tk.validate_ticket, lambda a, i: tk.refuse_ticket(a, i, "motif")):
        with pytest.raises(AuthorizationError):
            decide({**users["resp"], "channel": "n8n"}, t["id"])
    assert tk.get_ticket(users["resp"], t["id"])["status"] == tk.EN_ATTENTE


def _events(ticket_id):
    from src.database.connection import get_connection

    with get_connection() as conn:
        return conn.execute("SELECT event_id, event_type, status, attempts, payload FROM webhook_outbox "
                            "WHERE ticket_id=%s ORDER BY created_at, event_type", (ticket_id,)).fetchall()


def _make_due(ticket_id):
    from src.database.connection import get_connection

    with get_connection() as conn:
        conn.execute("UPDATE webhook_outbox SET next_attempt=0 WHERE ticket_id=%s", (ticket_id,))
        conn.commit()


def test_transitions_are_delivered_signed_without_personal_data(configured, users, receiver, monkeypatch):
    url, calls, _ = receiver
    monkeypatch.setenv("N8N_WEBHOOK_URL", url)
    t = tk.create_ticket(users["tech"], "PMP-101", title="Fuite", description="Fuite à la garniture")
    tk.submit_ticket(users["tech"], t["id"])
    n8n.deliver_pending()
    got = {}
    for headers, body in calls:
        n8n.verify(body, headers["X-MaintiDoc-Timestamp"], headers["X-MaintiDoc-Signature"])
        data = json.loads(body)
        assert headers["X-MaintiDoc-Event-Id"] == data["event_id"] and "@" not in body.decode()
        got[data["type"]] = data
    assert got["ticket.create"]["ticket"]["status"] == tk.BROUILLON
    assert got["ticket.submit"]["human_validation_required"] is True
    assert {e[2] for e in _events(t["id"])} == {"delivered"}


def test_failed_delivery_is_retried_then_succeeds_and_never_blocks_the_ticket(configured, users, receiver, monkeypatch):
    url, calls, state = receiver
    monkeypatch.setenv("N8N_WEBHOOK_URL", url)
    state["code"] = 503
    t = tk.create_ticket(users["tech"], "PMP-101", title="Bruit", description="Bruit au démarrage")
    n8n.deliver_pending()
    (eid, _, status, attempts, _), = _events(t["id"])
    assert (status, attempts) == ("pending", 1)
    n8n.deliver_pending()                                            # pas encore dû : aucun nouvel envoi
    assert len(calls) == 1
    state["code"] = 200
    _make_due(t["id"])
    n8n.deliver_pending()
    assert _events(t["id"])[0][2] == "delivered" and len(calls) == 2
    assert json.loads(calls[0][1])["event_id"] == json.loads(calls[1][1])["event_id"] == eid


def test_event_is_not_recorded_when_the_transition_fails(configured, users, receiver, monkeypatch):
    monkeypatch.setenv("N8N_WEBHOOK_URL", receiver[0])
    t = tk.create_ticket(users["tech"], "PMP-101", title="Transition", description="Transition refusée")
    with pytest.raises(ValueError):
        tk.validate_ticket(users["resp"], t["id"])                   # BROUILLON : validation impossible
    assert [e[1] for e in _events(t["id"])] == ["ticket.create"]


@pytest.mark.parametrize("url, ok", [("https://n8n.example.org/webhook/x", True), ("http://n8n:5678/webhook/x", True),
                                     ("http://n8n.example.org/webhook/x", False), ("file:///etc/passwd", False)])
def test_outbound_requires_https_outside_the_local_machine(configured, monkeypatch, url, ok):
    monkeypatch.setenv("N8N_WEBHOOK_URL", url)
    assert n8n.outbound_enabled() is ok
