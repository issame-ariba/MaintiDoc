"""Workflow BROUILLON -> EN ATTENTE DE VALIDATION -> VALIDÉ / REFUSÉ et validation humaine."""

from __future__ import annotations

import pytest

from src.maintenance import tickets as tk
from src.security.permissions import AuthorizationError

FIELDS = dict(title="Fuite garniture mécanique", description="Goutte à goutte au niveau de l'arbre",
              symptoms="Fuite visible, flaque sous la pompe", diagnosis="Usure du joint d'arbre (Grundfos p. 23)",
              probable_cause="Garniture usée", recommended_action="Remplacer le joint d'arbre",
              sources=[{"document": "CR, CRI, CRN, CRT", "manufacturer": "Grundfos", "page": 23,
                        "excerpt": "Check the pump for leaks"}])


def _new(user, eq="PMP-101", **kw):
    return tk.create_ticket(user, eq, **{**FIELDS, **kw})


def test_ticket_contains_all_required_fields_and_starts_as_draft(users):
    t = _new(users["tech"])
    assert t["status"] == tk.BROUILLON and t["status_label"] == "BROUILLON"
    for key in ("equipment_id", "description", "symptoms", "diagnosis", "probable_cause", "recommended_action",
                "sources", "created_at", "status"):
        assert t[key], key
    assert t["sources"][0]["page"] == 23 and t["origin"] == "humain"


def test_full_workflow_validate_by_other_responsable(users):
    t = _new(users["tech"])
    t = tk.submit_ticket(users["tech"], t["id"])
    assert t["status"] == tk.EN_ATTENTE and t["submitted_by"] == users["tech"]["email"]
    t = tk.validate_ticket(users["resp"], t["id"], "OK pour intervention", t["content_hash"])
    assert t["status"] == tk.VALIDE and t["decided_by"] == users["resp"]["email"]
    actions = [e["action"] for e in tk.ticket_events(users["resp"], t["id"])]
    assert actions == ["create", "submit", "validate"]


def test_refuse_requires_reason_and_can_be_revised(users):
    t = tk.submit_ticket(users["tech"], _new(users["tech"])["id"])
    with pytest.raises(ValueError):
        tk.refuse_ticket(users["resp"], t["id"], "")
    t = tk.refuse_ticket(users["resp"], t["id"], "Diagnostic insuffisant")
    assert t["status"] == tk.REFUSE and t["decision_comment"] == "Diagnostic insuffisant"
    t = tk.revise_ticket(users["tech"], t["id"])
    assert t["status"] == tk.BROUILLON


def test_technician_cannot_validate(users):
    t = tk.submit_ticket(users["tech"], _new(users["tech"])["id"])
    with pytest.raises(AuthorizationError):
        tk.validate_ticket(users["tech"], t["id"])


def test_cannot_validate_a_draft_not_submitted(users):
    t = _new(users["tech"])
    with pytest.raises(ValueError):
        tk.validate_ticket(users["resp"], t["id"])


def test_separation_of_duties_responsable_cannot_validate_own_ticket(users):
    t = tk.submit_ticket(users["resp"], _new(users["resp"])["id"])
    with pytest.raises(AuthorizationError):
        tk.validate_ticket(users["resp"], t["id"])
    assert tk.validate_ticket(users["resp2"], t["id"])["status"] == tk.VALIDE


def test_ai_channel_can_never_validate(users):
    t = tk.submit_ticket(users["tech"], _new(users["tech"], origin="agent_ia")["id"])
    for channel in ("agent", "mcp"):
        with pytest.raises(AuthorizationError):
            tk.validate_ticket({**users["resp"], "channel": channel}, t["id"])
    assert tk.get_ticket(users["resp"], t["id"])["status"] == tk.EN_ATTENTE


def test_decision_bound_to_displayed_content(users):
    t = tk.submit_ticket(users["tech"], _new(users["tech"])["id"])
    with pytest.raises(AuthorizationError):
        tk.validate_ticket(users["resp"], t["id"], expected_hash="0" * 64)


def test_only_drafts_are_editable(users):
    t = _new(users["tech"])
    t = tk.update_ticket(users["tech"], t["id"], diagnosis="Nouveau diagnostic")
    assert t["diagnosis"] == "Nouveau diagnostic"
    tk.submit_ticket(users["tech"], t["id"])
    with pytest.raises(ValueError):
        tk.update_ticket(users["tech"], t["id"], title="Modification interdite")


def test_reader_and_out_of_scope_are_refused(users):
    with pytest.raises(AuthorizationError):
        _new(users["lect"])
    with pytest.raises(AuthorizationError):
        _new(users["tech"], eq="CMP-205")               # hors périmètre
    with pytest.raises(ValueError):
        _new(users["tech"], eq="pas-un-code")


def test_technician_sees_only_own_scope(users):
    other = _new(users["tech2"], eq="CMP-205")
    visible = {t["id"] for t in tk.list_tickets(users["tech"])}
    assert other["id"] not in visible
    with pytest.raises(AuthorizationError):
        tk.get_ticket(users["tech"], other["id"])
    assert other["id"] in {t["id"] for t in tk.list_tickets(users["resp"])}


def test_record_and_search_intervention(users):
    from datetime import date

    out = tk.record_intervention(users["tech"], "PMP-101", date.today().isoformat(),
                                 "Vibration pytest anormale", "Contrôle alignement pytest")
    assert out["status"] == "recorded"
    res = tk.search_interventions(users["tech"], "pytest alignement", "PMP-101")
    assert any(i["id"] == out["intervention"]["id"] for i in res["interventions"])
    with pytest.raises(ValueError):
        tk.record_intervention(users["tech"], "PMP-101", "2999-01-01", "futur", "impossible")
    with pytest.raises(AuthorizationError):
        tk.record_intervention(users["tech"], "CMP-205", date.today().isoformat(), "hors", "périmètre")
