"""Fixtures partagées.

Les tests écrivent dans la base PostgreSQL réelle du projet (conteneur pgvector),
uniquement des lignes rattachées à des comptes « *@pytest.maintidoc.local »,
supprimées en fin de session. Aucune donnée existante n'est modifiée.

Marqueurs :
    llm     tests qui appellent réellement Qwen3 / Qwen2.5-VL via Ollama (lents)
    docker  tests de la pile Docker Compose déployée (ports 8002 / 8502 / 8003)
"""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("WORKFLOW_CHECKPOINT", "memory")      # la persistance a son propre test (test_workflow.py)
os.environ["N8N_WEBHOOK_URL"] = ""                          # aucun envoi n8n réel pendant les tests

TEST_DOMAIN = "pytest.maintidoc.local"
TEST_MCP_PORT = int(os.getenv("TEST_MCP_PORT", "23999"))


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: appelle réellement Ollama (Qwen3 / Qwen2.5-VL)")
    config.addinivalue_line("markers", "docker: teste la pile Docker Compose déployée")


def port_open(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


def ollama_ready() -> bool:
    try:
        import requests

        from src.config import LLM_MODEL, OLLAMA_BASE_URL

        names = {m["name"] for m in requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3).json()["models"]}
        return LLM_MODEL in names
    except Exception:
        return False


@pytest.fixture(scope="session")
def db():
    from src.maintenance import service, tickets

    tickets.init_schema()
    return service


@pytest.fixture(scope="session")
def users(db):
    from src.database.models import create_user, get_user_by_email

    tag = secrets.token_hex(3)
    spec = {
        "tech": ("technicien", ["PMP-101", "PMP-102", "CMP-204"]),
        "tech2": ("technicien", ["CMP-205"]),
        "resp": ("responsable", []),
        "resp2": ("responsable", []),
        "lect": ("lecteur", []),
    }
    out = {}
    for key, (role, machines) in spec.items():
        email = f"{key}.{tag}@{TEST_DOMAIN}"
        password = secrets.token_urlsafe(16)
        create_user(email, password, role)
        if machines:
            db.assign_machines(email, machines)
        out[key] = {**get_user_by_email(email), "password": password}
    yield out
    from src.database.connection import get_connection

    emails = [u["email"] for u in out.values()]
    with get_connection() as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM maintenance_tickets WHERE created_by = ANY(%s)",
                                          (emails,)).fetchall()]
        conn.execute("DELETE FROM ticket_events WHERE ticket_id = ANY(%s) OR actor_email = ANY(%s)", (ids, emails))
        conn.execute("DELETE FROM approval_tokens WHERE user_email = ANY(%s)", (emails,))
        conn.execute("DELETE FROM ticket_approvals WHERE ticket_id = ANY(%s) OR approver_email = ANY(%s)",
                     (ids, emails))
        conn.execute("DELETE FROM maintenance_tickets WHERE created_by = ANY(%s)", (emails,))
        conn.execute("DELETE FROM ticket_drafts WHERE user_email = ANY(%s)", (emails,))
        conn.execute("DELETE FROM interventions WHERE technicien = ANY(%s) OR technicien LIKE %s",
                     (emails, "pytest-%"))
        conn.execute("DELETE FROM user_machines WHERE user_email = ANY(%s)", (emails,))
        for table in ("telegram_links", "api_sessions", "chat_messages"):
            if conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0]:
                conn.execute(f"DELETE FROM {table} WHERE user_email = ANY(%s)", (emails,))
        conn.execute("DELETE FROM users WHERE email = ANY(%s)", (emails,))
        conn.commit()


@pytest.fixture(scope="session")
def mcp_http(db):
    """Serveur MCP Streamable HTTP lancé depuis le code courant pour la session de tests."""
    from src.mcp import client

    url = f"http://127.0.0.1:{TEST_MCP_PORT}/mcp"
    proc = None
    if not port_open("127.0.0.1", TEST_MCP_PORT):
        env = {**os.environ, "MCP_HOST": "127.0.0.1", "MCP_PORT": str(TEST_MCP_PORT), "PYTHONPATH": str(ROOT)}
        proc = subprocess.Popen([sys.executable, "-m", "src.mcp.server"], cwd=ROOT, env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            if port_open("127.0.0.1", TEST_MCP_PORT):
                break
            time.sleep(0.5)
        else:
            proc.kill()
            pytest.fail("Le serveur MCP de test n'a pas démarré")
    previous = client.MCP_URL
    client.MCP_URL = url
    yield url
    client.MCP_URL = previous
    if proc:
        proc.terminate()
        proc.wait(10)
