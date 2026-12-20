"""Serveur MCP réel (Streamable HTTP et STDIO) interrogé avec le client du SDK MCP officiel."""

from __future__ import annotations

import asyncio
import time
from datetime import date

import jwt
import pytest

from src.mcp import client as mcp
from src.mcp.server import TOOL_NAMES
from src.security import tokens


def test_tools_list_http_exposes_exactly_the_maintenance_tools(mcp_http):
    names = {t["name"] for t in mcp.list_tools()}
    assert names == set(TOOL_NAMES)
    assert not any("valid" in n or "confirm" in n or "approve" in n for n in names)   # jamais de validation


def test_tools_list_stdio_transport(db):
    assert {t["name"] for t in mcp.list_tools(transport="stdio")} == set(TOOL_NAMES)


def test_stdio_call_with_identity_in_meta(users):
    res = mcp.get_equipment_history(users["tech"], "PMP-101", transport="stdio")
    assert res["status"] == "ok" and res["equipment_id"] == "PMP-101"


def test_history_ok_in_scope_and_refused_out_of_scope(users, mcp_http):
    ok = mcp.get_equipment_history(users["tech"], "PMP-101")
    assert ok["status"] == "ok" and ok["interventions"]
    ko = mcp.get_equipment_history(users["tech"], "CMP-205")
    assert ko["status"] == "error" and ko["code"] == "forbidden"


def test_reader_role_refused(users, mcp_http):
    assert mcp.get_equipment_history(users["lect"], "PMP-101")["code"] == "forbidden"


def test_responsable_sees_all_machines(users, mcp_http):
    assert mcp.get_equipment_history(users["resp"], "CMP-205")["status"] == "ok"


def test_call_without_identity_refused(mcp_http):
    async def call():
        async with mcp.open_session(None) as (session, _):
            return mcp._decode(await session.call_tool("get_equipment_history", {"equipment_id": "PMP-101"}))

    assert asyncio.run(call())["code"] == "forbidden"


def test_forged_and_expired_identity_refused(users, mcp_http, monkeypatch):
    forged = jwt.encode({"sub": users["resp"]["email"], "aud": tokens.ACTOR_AUDIENCE, "iss": tokens.ISSUER,
                         "exp": int(time.time()) + 60}, "mauvaise-cle-" * 4, algorithm="HS256")
    monkeypatch.setattr(mcp, "_actor_token", lambda user: forged)
    assert mcp.get_equipment_history(users["resp"], "PMP-101")["code"] == "forbidden"
    monkeypatch.setattr(mcp, "_actor_token",
                        lambda user: tokens.issue_actor_assertion(user["email"], user["role"], ttl_s=-10))
    assert mcp.get_equipment_history(users["resp"], "PMP-101")["code"] == "forbidden"


def test_invalid_equipment_rejected(users, mcp_http):
    assert mcp.get_equipment_history(users["resp"], "DROP TABLE")["code"] == "invalid_request"


def test_create_ticket_draft_is_only_a_draft(users, mcp_http):
    from src.maintenance import tickets

    res = mcp.create_ticket_draft(users["tech"], "PMP-101", "Fuite garniture (MCP)", "Fuite au joint d'arbre",
                                  symptoms="fuite", diagnosis="joint usé", recommended_action="remplacer le joint")
    assert res["status"] == "draft_created"
    t = tickets.get_ticket(users["resp"], res["ticket"]["id"])
    assert t["status"] == tickets.BROUILLON and t["origin"] == "agent_ia"
    opened = mcp.get_open_tickets(users["tech"], "PMP-101")
    assert any(x["id"] == t["id"] for x in opened["tickets"])


def test_create_ticket_draft_refused_for_reader_and_out_of_scope(users, mcp_http):
    assert mcp.create_ticket_draft(users["lect"], "PMP-101", "x titre", "description")["code"] == "forbidden"
    assert mcp.create_ticket_draft(users["tech"], "CMP-205", "x titre", "description")["code"] == "forbidden"


def test_record_and_search_intervention_via_mcp(users, mcp_http):
    res = mcp.record_intervention(users["tech"], "CMP-204", date.today().isoformat(), "Pression basse pytest",
                                  "Remplacement filtre pytest")
    assert res["status"] == "recorded"
    found = mcp.search_interventions(users["tech"], "pytest filtre", "CMP-204")
    assert any(i["id"] == res["intervention"]["id"] for i in found["interventions"])
    assert mcp.record_intervention(users["lect"], "CMP-204", date.today().isoformat(), "x", "y")["status"] == "error"


def test_langchain_mcp_adapter_loads_read_only_tools(users, mcp_http):
    pytest.importorskip("langchain_mcp_adapters")
    tools = asyncio.run(mcp.alangchain_tools(users["tech"], url=mcp_http))
    assert {t.name for t in tools} == {"get_equipment_history", "search_interventions", "get_open_tickets"}


def test_unavailable_server_returns_structured_error(users):
    res = mcp.safe_call(mcp.get_equipment_history, users["tech"], "PMP-101", url="http://127.0.0.1:1/mcp")
    assert res["status"] == "error" and res["code"] == "mcp_unavailable"


# ---------------------------------------------------------------------------
# create_ticket(equipment_id, title, description, approval_token) — feuille de route, étape 3
# ---------------------------------------------------------------------------
def _validated(users, title="Fuite garniture (ordre de travail)"):
    from src.maintenance import tickets as tk

    t = tk.create_ticket(users["tech"], "PMP-101", title=title, description="Fuite constatée au niveau du joint.")
    tk.submit_ticket(users["tech"], t["id"])
    v = tk.validate_ticket(users["resp"], t["id"], "OK", tk.get_ticket(users["resp"], t["id"])["content_hash"])
    return v, v.pop("approval_token")


def test_create_ticket_requires_human_approval_token_and_is_idempotent(users, mcp_http):
    t, token = _validated(users)
    first = mcp.create_ticket(users["resp"], "PMP-101", t["title"], t["description"], token)
    assert first["status"] == "created" and first["work_order"].startswith("OT-")
    replay = mcp.create_ticket(users["resp"], "PMP-101", t["title"], t["description"], token)
    assert replay["status"] == "already_created" and replay["idempotent"]
    assert replay["work_order"] == first["work_order"]                       # aucun doublon


def test_create_ticket_rejects_missing_forged_or_foreign_tokens(users, mcp_http):
    t, token = _validated(users, "Vibration palier (contrôles jeton)")
    args = ("PMP-101", t["title"], t["description"])
    assert mcp.create_ticket(users["resp"], *args, "")["code"] == "forbidden"
    forged = jwt.encode({"sub": users["resp"]["email"], "jti": "x"}, "mauvaise-cle-de-signature-32-octets!!",
                        algorithm="HS256")
    assert mcp.create_ticket(users["resp"], *args, forged)["code"] == "forbidden"
    # contenu modifié après approbation
    assert mcp.create_ticket(users["resp"], "PMP-101", t["title"] + " (modifié)", t["description"],
                             token)["code"] == "forbidden"
    # jeton d'un autre responsable / appel par un technicien
    assert mcp.create_ticket(users["resp2"], *args, token)["code"] == "forbidden"
    assert mcp.create_ticket(users["tech"], *args, token)["code"] == "forbidden"
    # le jeton reste utilisable par son titulaire légitime
    assert mcp.create_ticket(users["resp"], *args, token)["status"] == "created"


def test_validate_and_transmit_end_to_end(users, mcp_http):
    from src.maintenance import approval, tickets as tk

    t = tk.create_ticket(users["tech"], "PMP-101", title="Bruit roulement moteur", description="Bruit anormal.")
    tk.submit_ticket(users["tech"], t["id"])
    out = approval.validate_and_transmit(users["resp"], t["id"], "OK",
                                         tk.get_ticket(users["resp"], t["id"])["content_hash"])
    assert out["ticket"]["status"] == tk.VALIDE and out["ticket"]["work_order"] == out["transmission"]["work_order"]
    assert "approval_token" not in str(out)                                  # jamais renvoyé
    actions = [e["action"] for e in tk.ticket_events(users["resp"], t["id"])]
    assert actions == ["create", "submit", "validate", "create_work_order"]
    with pytest.raises(ValueError):                                          # déjà transmis
        approval.retransmit(users["resp"], t["id"])
