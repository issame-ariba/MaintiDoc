"""
Agent MaintiDoc construit avec ``langchain.agents.create_agent`` et des MIDDLEWARES
(API LangChain v1, telle que présentée dans le support de cours « Projet IA Générative
Multi-Modale », section LangChain : create_agent, wrap_tool_call, dynamic_prompt,
garde-fous, checkpointer).

Même boîte à outils que l'agent ReAct LangGraph (src/agent/tools.py), mêmes règles :
réponses sourcées, aucune validation de ticket, aucun pilotage d'équipement.

Middlewares :
    guard_injection      before_model : détecte une injection de prompt dans le dernier
                         message utilisateur et le remplace par sa version assainie
    role_prompt          dynamic_prompt : consignes adaptées au rôle authentifié
                         (lecteur : documentation seule)
    handle_tool_errors   wrap_tool_call : une erreur d'outil devient un ToolMessage
                         explicite au lieu d'interrompre l'agent
    ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS) : borne le nombre d'appels d'outils

Usage : ask(question, user) ou build_agent(llm=...) pour l'injecter dans un graphe.
"""

from __future__ import annotations

import os
import uuid

from langchain.agents import create_agent
from langchain.agents.middleware import (ModelRequest, ToolCallLimitMiddleware, before_model, dynamic_prompt,
                                         wrap_tool_call)
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.graph import SYSTEM_PROMPT
from src.agent.tools import TOOLS
from src.security.input_validator import detect_injection, sanitize_user_input

MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "4"))
DOC_TOOLS = {"search_manuals_tool", "table_retriever_tool", "figure_search_tool", "image_retriever_tool",
             "analyser_image_tool", "list_documents_tool", "get_page_context_tool"}


@before_model
def guard_injection(state, runtime) -> dict | None:
    """Garde-fou : assainit le dernier message utilisateur s'il contient une injection."""
    msgs = state["messages"]
    last = next((m for m in reversed(msgs) if isinstance(m, HumanMessage)), None)
    if last is None or not isinstance(last.content, str) or not detect_injection(last.content):
        return None
    try:
        from src.security.permissions import get_auth_context, log_access

        u = get_auth_context()
        log_access("prompt_injection_detected", u.get("email"), u.get("role"), False, "middleware agent")
    except Exception:
        pass
    return {"messages": [HumanMessage(content=sanitize_user_input(last.content), id=last.id)]}


@dynamic_prompt
def role_prompt(request: ModelRequest) -> str:
    """Prompt système dynamique selon le rôle de l'utilisateur authentifié (jamais fourni par le LLM)."""
    from src.security.permissions import get_auth_context

    try:
        role = get_auth_context().get("role", "lecteur")
    except Exception:
        role = "lecteur"
    extra = {
        "lecteur": "\nRôle de l'utilisateur : LECTEUR. Documentation uniquement : n'appelle aucun outil d'historique, "
                   "de ticket ni de garantie.",
        "technicien": "\nRôle de l'utilisateur : TECHNICIEN (périmètre machines limité, vérifié par le serveur).",
        "responsable": "\nRôle de l'utilisateur : RESPONSABLE. La validation des tickets se fait dans l'interface, "
                       "jamais par toi.",
    }.get(role, "")
    return SYSTEM_PROMPT + extra


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Une exception d'outil est renvoyée au modèle sous forme de message, sans casser l'exécution."""
    try:
        return handler(request)
    except Exception as exc:
        return ToolMessage(content=f"Erreur de l'outil {request.tool_call['name']} : {exc.__class__.__name__}: "
                                   f"{exc}. Réponds avec les sources déjà obtenues ou signale la limite.",
                           tool_call_id=request.tool_call["id"], status="error")


def _default_llm():
    from langchain_ollama import ChatOllama

    from src.config import LLM_MODEL, OLLAMA_BASE_URL

    return ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False, num_ctx=8192,
                      num_predict=900, keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"))


def tools_for(role: str):
    return [t for t in TOOLS if role != "lecteur" or t.name in DOC_TOOLS]


def build_agent(llm=None, role: str = "technicien", checkpointer=None):
    return create_agent(
        model=llm or _default_llm(), tools=tools_for(role),
        middleware=[guard_injection, role_prompt, handle_tool_errors,
                    ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="continue")],
        checkpointer=checkpointer or InMemorySaver(), name="maintidoc_middleware_agent")


def ask(question: str, user: dict, *, llm=None, thread_id: str | None = None) -> dict:
    """Exécuter l'agent au nom de l'utilisateur authentifié ; retourne réponse et trace d'outils."""
    from src.security.permissions import acting_as

    agent = build_agent(llm, user.get("role", "lecteur"))
    cfg = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}
    with acting_as(user):
        out = agent.invoke({"messages": [HumanMessage(question)]}, cfg)
    msgs = out["messages"]
    calls = [tc["name"] for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]
    return {"answer": msgs[-1].content, "tool_calls": calls,
            "tool_errors": [m.content for m in msgs if isinstance(m, ToolMessage) and m.status == "error"],
            "messages": msgs}
