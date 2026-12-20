"""
Client MCP MaintiDoc (Étape 3, L3.3) — vrai client du SDK MCP officiel.

Le client ouvre une session MCP (initialize -> tools/list -> tools/call) avec
le serveur src/mcp/server.py, par l'un des transports standard :

    MCP_TRANSPORT=http  (défaut) : Streamable HTTP sur MCP_URL (http://127.0.0.1:23000/mcp)
    MCP_TRANSPORT=stdio          : lance « python -m src.mcp.server --stdio » en sous-processus

Pour chaque appel, le client joint une ASSERTION D'IDENTITÉ signée pour
l'utilisateur déjà authentifié par le backend (JWT FastAPI, session Streamlit,
compte Telegram lié). Elle voyage dans l'en-tête HTTP X-MaintiDoc-Actor (ou
_meta en STDIO), jamais dans les arguments visibles par le LLM.

Intégration LangChain/LangGraph : ``langchain_tools(user)`` charge les outils
avec ``langchain_mcp_adapters`` (MultiServerMCPClient) quand le paquet est
installé, l'en-tête d'identité étant fixé par le backend.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from src.config import PROJECT_ROOT
from src.security.tokens import issue_actor_assertion

MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:23000/mcp")
MCP_TRANSPORT = os.getenv("MCP_TRANSPORT", "http").lower()
EXPECTED_TOOLS = {"get_equipment_history", "search_interventions", "get_open_tickets", "create_ticket_draft",
                  "create_ticket", "record_intervention"}


class MCPClientError(RuntimeError):
    """Serveur MCP injoignable ou réponse invalide."""


def _actor_token(user: dict) -> str:
    if not user or not user.get("email") or not user.get("is_active", True):
        raise MCPClientError("Accès refusé : aucun utilisateur authentifié.")
    return issue_actor_assertion(user["email"], user.get("role", ""))


@asynccontextmanager
async def open_session(user: dict | None = None, transport: str | None = None, url: str | None = None):
    """Ouvrir une session MCP initialisée (handshake JSON-RPC 2.0)."""
    transport = (transport or MCP_TRANSPORT).lower()
    token = _actor_token(user) if user else None
    if transport == "stdio":
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "src.mcp.server", "--stdio"],
            cwd=str(PROJECT_ROOT), env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session, token
    else:
        headers = {"X-MaintiDoc-Actor": token} if token else {}
        async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(30, read=120)) as http:
            async with streamable_http_client(url or MCP_URL, http_client=http) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session, token


def _decode(result) -> dict:
    if getattr(result, "structuredContent", None):
        data = result.structuredContent
        return data.get("result", data) if set(data) == {"result"} else data
    for block in result.content or []:
        if getattr(block, "type", "") == "text":
            try:
                return json.loads(block.text)
            except json.JSONDecodeError:
                return {"status": "error", "code": "tool_error", "message": block.text}
    return {"status": "error", "code": "empty_response", "message": "Réponse MCP vide."}


async def alist_tools(transport: str | None = None, url: str | None = None) -> list[dict]:
    """Découverte des outils (tools/list) — ne nécessite pas d'identité."""
    async with open_session(None, transport, url) as (session, _):
        tools = await session.list_tools()
    return [{"name": t.name, "description": t.description, "input_schema": t.inputSchema}
            for t in tools.tools]


async def acall_tool(user: dict, name: str, arguments: dict[str, Any],
                     transport: str | None = None, url: str | None = None) -> dict:
    """Appeler un outil MCP au nom de l'utilisateur authentifié."""
    if name not in EXPECTED_TOOLS:
        raise MCPClientError(f"Outil MCP inconnu : {name}")
    transport = (transport or MCP_TRANSPORT).lower()
    try:
        async with open_session(user, transport, url) as (session, token):
            meta = {"maintidoc_actor": token} if transport == "stdio" else None
            result = await session.call_tool(name, arguments, meta=meta)
    except MCPClientError:
        raise
    except Exception as exc:  # transport, connexion refusée, etc.
        raise MCPClientError(f"Serveur MCP indisponible ({transport}) : {exc.__class__.__name__}: {exc}") from exc
    return _decode(result)


def _run(coro):
    """Exécuter une coroutine depuis du code synchrone (API sync, Streamlit, tests)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Appelé depuis une boucle active : exécuter dans un thread dédié
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


# --- API synchrone utilisée par l'agent, l'API FastAPI et Streamlit ---------
def list_tools(**kw) -> list[dict]:
    return _run(alist_tools(**kw))


def get_equipment_history(user: dict, equipment_id: str, **kw) -> dict:
    return _run(acall_tool(user, "get_equipment_history", {"equipment_id": equipment_id}, **kw))


def get_open_tickets(user: dict, equipment_id: str = "", **kw) -> dict:
    return _run(acall_tool(user, "get_open_tickets", {"equipment_id": equipment_id or ""}, **kw))


def search_interventions(user: dict, query: str, equipment_id: str = "", **kw) -> dict:
    return _run(acall_tool(user, "search_interventions", {"query": query or "", "equipment_id": equipment_id or ""},
                           **kw))


def create_ticket_draft(user: dict, equipment_id: str, title: str, description: str, *, symptoms: str = "",
                        diagnosis: str = "", probable_cause: str = "", recommended_action: str = "",
                        priority: str = "moyenne", **kw) -> dict:
    return _run(acall_tool(user, "create_ticket_draft", {
        "equipment_id": equipment_id, "title": title, "description": description, "symptoms": symptoms,
        "diagnosis": diagnosis, "probable_cause": probable_cause, "recommended_action": recommended_action,
        "priority": priority}, **kw))


def record_intervention(user: dict, equipment_id: str, date: str, symptom: str, action: str,
                        technician: str = "", status: str = "cloturee", **kw) -> dict:
    return _run(acall_tool(user, "record_intervention", {
        "equipment_id": equipment_id, "date": date, "symptom": symptom, "action": action,
        "technician": technician, "status": status}, **kw))


def create_ticket(user: dict, equipment_id: str, title: str, description: str, approval_token: str,
                  **kw) -> dict:
    """Ordre de travail d'un ticket validé (jeton d'approbation humaine obligatoire)."""
    return _run(acall_tool(user, "create_ticket", {
        "equipment_id": equipment_id, "title": title, "description": description,
        "approval_token": approval_token}, **kw))


def transmit_validated(user: dict, ticket: dict, approval_token: str, **kw) -> dict:
    """Après validation humaine : transmettre le ticket au service de maintenance via MCP."""
    return safe_call(create_ticket, user, ticket["equipment_id"], ticket["title"], ticket["description"],
                     approval_token, **kw)


def safe_call(fn, *args, **kwargs) -> dict:
    """Appel MCP qui ne lève jamais : erreur de transport -> réponse structurée."""
    try:
        return fn(*args, **kwargs)
    except MCPClientError as exc:
        return {"status": "error", "code": "mcp_unavailable", "message": str(exc)}


def is_available(**kw) -> bool:
    try:
        return EXPECTED_TOOLS <= {t["name"] for t in list_tools(**kw)}
    except Exception:
        return False


async def alangchain_tools(user: dict, url: str | None = None):
    """Outils MCP au format LangChain via MultiServerMCPClient (langchain-mcp-adapters).

    Seuls les outils de CONSULTATION sont exposés ici ; aucun outil MCP ne valide un ticket.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({
        "maintidoc": {"transport": "streamable_http", "url": url or MCP_URL,
                      "headers": {"X-MaintiDoc-Actor": _actor_token(user)}},
    })
    tools = await client.get_tools()
    return [t for t in tools if t.name in ("get_equipment_history", "search_interventions", "get_open_tickets")]
