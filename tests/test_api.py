"""API FastAPI : vérifie le CONTENU des réponses (pas seulement le code HTTP)."""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from tests.test_workflow import FakeLLM


@pytest.fixture(scope="module")
def client(users, mcp_http):
    from src.api.app import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def fake_llm(monkeypatch):
    from langchain_core.messages import AIMessage

    from src.rag import chain

    class _LLM(FakeLLM):
        def invoke(self, _):
            return AIMessage("preventive maintenance pump checks")

    monkeypatch.setattr(chain, "get_llm", lambda *a, **k: _LLM())


def _login(client, u):
    r = client.post("/auth/login", json={"email": u["email"], "password": u["password"]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_login_and_auth_required(client, users):
    assert client.post("/auth/login", json={"email": users["tech"]["email"], "password": "faux"}).status_code == 401
    for path in ("/auth/me", "/tickets", "/documents"):
        assert client.get(path).status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer abc.def.ghi"}).status_code == 401
    h = _login(client, users["tech"])
    assert client.get("/auth/me", headers=h).json()["role"] == "technicien"
    client.post("/auth/logout", headers=h)
    assert client.get("/auth/me", headers=h).status_code == 401


def test_health_reports_real_checks(client):
    body = client.get("/health").json()
    assert body["checks"]["postgres"] == "ok"
    assert body["checks"]["pgvector"]["total_elements"] >= 21679 * 0.98   # index de référence ou reconstruit
    assert set(body["checks"]["mcp"]["tools"]) >= {"get_equipment_history", "create_ticket_draft"}


def test_documents_lists_three_manuals(client, users):
    body = client.get("/documents", headers=_login(client, users["lect"])).json()
    assert {d["manufacturer"] for d in body["documents"]} == {"Grundfos", "Atlas Copco", "SKF"}
    assert body["index"]["backend"] == "PGVector"


def test_search_uses_pgvector_with_pages(client, users):
    r = client.post("/search", json={"query": "maintenance préventive pompe centrifuge Grundfos", "k": 5},
                    headers=_login(client, users["lect"]))
    srcs = r.json()["sources"]
    assert srcs and all(s["manufacturer"] == "Grundfos" and s["page"] >= 1 for s in srcs)


def test_ask_returns_sourced_answer(client, users, fake_llm):
    r = client.post("/ask", json={"question": "Maintenance préventive d'une pompe centrifuge Grundfos ?"},
                    headers=_login(client, users["tech"]))
    body = r.json()
    assert body["answer"]["grounded"] and body["answer"]["citations"][0]["manufacturer"] == "Grundfos"
    assert body["answer"]["citations"][0]["page"] >= 1


def test_ticket_workflow_through_api_with_human_validation(client, users, mcp_http):
    ht, hr, hr2 = _login(client, users["tech"]), _login(client, users["resp"]), _login(client, users["resp2"])
    r = client.post("/tickets", headers=ht, json={
        "equipment_id": "PMP-101", "title": "Fuite garniture API", "description": "Fuite au joint d'arbre",
        "symptoms": "flaque", "diagnosis": "joint usé", "probable_cause": "usure",
        "recommended_action": "remplacer le joint", "sources": [{"manufacturer": "Grundfos", "page": 23}]})
    assert r.status_code == 201 and r.json()["status"] == "brouillon"
    tid = r.json()["id"]
    assert client.post(f"/tickets/{tid}/validate", headers=hr, json={}).status_code == 409    # pas soumis
    assert client.post(f"/tickets/{tid}/submit", headers=ht).json()["status"] == "en_attente_validation"
    assert client.post(f"/tickets/{tid}/validate", headers=ht, json={}).status_code == 403    # technicien
    t = client.get(f"/tickets/{tid}", headers=hr).json()
    assert client.post(f"/tickets/{tid}/refuse", headers=hr, json={"comment": ""}).status_code == 400
    v = client.post(f"/tickets/{tid}/validate", headers=hr2,
                    json={"comment": "ok", "content_hash": t["content_hash"]}).json()
    assert v["ticket"]["status"] == "valide" and v["ticket"]["decided_by"] == users["resp2"]["email"]
    # ordre de travail créé via l'outil MCP create_ticket (jeton d'approbation jamais renvoyé au client)
    assert v["transmission"]["status"] == "created" and v["transmission"]["work_order"].startswith("OT-")
    assert "approval_token" not in str(v)
    tr = client.post(f"/tickets/{tid}/transmit", headers=hr2)                               # déjà transmis
    assert tr.status_code == 400 and "déjà transmis" in tr.json()["detail"]
    events = client.get(f"/tickets/{tid}", headers=hr).json()["events"]
    assert [e["action"] for e in events] == ["create", "submit", "validate", "create_work_order"]


def test_reader_cannot_create_ticket(client, users):
    r = client.post("/tickets", headers=_login(client, users["lect"]),
                    json={"equipment_id": "PMP-101", "title": "x titre", "description": "description"})
    assert r.status_code == 403


def test_history_and_interventions_via_mcp(client, users):
    h = _login(client, users["tech"])
    assert client.get("/history/PMP-101", headers=h).json()["interventions"]
    assert client.get("/history/CMP-205", headers=h).status_code == 403
    r = client.post("/interventions", headers=h, json={"equipment_id": "PMP-101", "date": date.today().isoformat(),
                                                        "symptom": "Bruit API pytest", "action": "Graissage pytest"})
    assert r.status_code == 201 and r.json()["status"] == "recorded"
    found = client.get("/interventions/search", params={"q": "pytest graissage"}, headers=h).json()
    assert found["count"] >= 1


def test_input_validation(client, users):
    h = _login(client, users["tech"])
    assert client.post("/ask", json={"question": ""}, headers=h).status_code == 422
    assert client.post("/tickets", headers=h, json={"equipment_id": "DROP;--", "title": "abc",
                                                    "description": "abc"}).status_code == 422
