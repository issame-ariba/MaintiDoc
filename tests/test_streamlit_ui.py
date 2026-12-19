"""Interface Streamlit exécutée en headless (st.testing AppTest) : aucune page ne lève d'exception."""

from __future__ import annotations

import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

PAGES = ["app_pages/tickets.py", "app_pages/history.py", "app_pages/conversations.py", "app_pages/documents.py",
         "app_pages/system.py", "app_pages/search.py", "app_pages/assistant.py"]


def _login(at: AppTest, user: dict) -> AppTest:
    at.session_state["_maintidoc_auth"] = True
    at.session_state["_maintidoc_email"] = user["email"]
    at.session_state["_maintidoc_role"] = user["role"]
    return at


def test_login_form_shown_when_not_authenticated():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert any("Connexion" in t.value for t in at.title)


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("role", ["tech", "resp", "lect"])
def test_pages_render_without_exception(page, role, users, mcp_http):
    at = _login(AppTest.from_file(str(ROOT / page), default_timeout=180), users[role]).run()
    assert not at.exception, [e.message for e in at.exception]


def test_responsable_sees_validation_buttons_for_pending_ticket(users, mcp_http):
    from src.maintenance import tickets as tk

    t = tk.create_ticket(users["tech"], "PMP-101", title="UI validation", description="Test interface")
    tk.submit_ticket(users["tech"], t["id"])
    at = _login(AppTest.from_file(str(ROOT / "app_pages/tickets.py"), default_timeout=120), users["resp"]).run()
    labels = [b.label for b in at.button]
    assert "Valider" in labels and "Refuser" in labels
    at_tech = _login(AppTest.from_file(str(ROOT / "app_pages/tickets.py"), default_timeout=120), users["tech"]).run()
    assert "Valider" not in [b.label for b in at_tech.button]


def test_reader_is_blocked_from_tickets(users):
    at = _login(AppTest.from_file(str(ROOT / "app_pages/tickets.py"), default_timeout=60), users["lect"]).run()
    assert any("lecture seule" in i.value.lower() for i in at.info)
