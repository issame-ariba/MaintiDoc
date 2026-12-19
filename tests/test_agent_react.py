"""Agent ReAct LangGraph : outils, transitions mind -> body -> mind, limite d'appels, erreurs."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agent import graph
from src.agent.tools import TOOLS
from src.security.permissions import acting_as


class ScriptedLLM:
    """Modèle à appels d'outils scriptés (remplace Qwen3 pour tester le graphe)."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.script.pop(0) if self.script else AIMessage("Réponse finale (Grundfos, p. 23).")


def _call(name, args, i=1):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


def test_no_validation_tool_is_exposed_to_the_llm():
    names = {t.name for t in TOOLS}
    assert "prepare_ticket_draft_tool" in names and "search_manuals_tool" in names
    assert not any(w in n for n in names for w in ("confirm", "valid", "approve"))


def test_tool_identity_never_in_arguments():
    for t in TOOLS:
        props = set((t.args or {}).keys())
        assert not props & {"email", "user", "role", "user_email", "actor"}, t.name


def test_react_cycle_search_then_answer(users):
    llm = ScriptedLLM([_call("search_manuals_tool", {"requete": "preventive maintenance checks regular intervals",
                                                     "fabricant": "Grundfos"})])
    agent = graph.build_agent(checkpointer=InMemorySaver(), llm=llm)
    with acting_as(users["tech"]):
        out = agent.invoke({"messages": [HumanMessage("Maintenance préventive pompe Grundfos ?")]},
                           {"configurable": {"thread_id": "t1"}})
    tool_msgs = [m for m in out["messages"] if m.type == "tool"]
    data = json.loads(tool_msgs[0].content)
    assert data["sources"] and data["sources"][0]["manufacturer"] == "Grundfos"
    assert out["messages"][-1].content.startswith("Réponse finale") and llm.calls == 2


def test_tool_call_limit_forces_final_answer(users, monkeypatch):
    monkeypatch.setattr(graph, "MAX_TOOL_CALLS", 2)
    loop = [_call("list_documents_tool", {}, i) for i in range(10)]
    llm = ScriptedLLM(loop)
    agent = graph.build_agent(checkpointer=InMemorySaver(), llm=llm)
    with acting_as(users["tech"]):
        out = agent.invoke({"messages": [HumanMessage("boucle")]}, {"configurable": {"thread_id": "t2"},
                                                                     "recursion_limit": 20})
    assert sum(m.type == "tool" for m in out["messages"]) == 2


def test_tool_error_is_returned_to_the_model_not_raised(users):
    llm = ScriptedLLM([_call("get_page_context_tool", {"pdf_name": "inconnu.pdf", "page": 1})])
    agent = graph.build_agent(checkpointer=InMemorySaver(), llm=llm)
    with acting_as(users["tech"]):
        out = agent.invoke({"messages": [HumanMessage("page")]}, {"configurable": {"thread_id": "t3"}})
    assert "absent du corpus" in [m for m in out["messages"] if m.type == "tool"][0].content


def test_mcp_tools_use_authenticated_identity(users, mcp_http):
    from src.agent.tools import get_equipment_history_mcp_tool, prepare_ticket_draft_tool

    with acting_as(users["tech"]):
        ok = json.loads(get_equipment_history_mcp_tool.invoke({"equipment_id": "PMP-101"}))
        denied = json.loads(get_equipment_history_mcp_tool.invoke({"equipment_id": "CMP-205"}))
        draft = json.loads(prepare_ticket_draft_tool.invoke({"equipment_id": "PMP-101", "title": "Test agent",
                                                             "description": "Proposition de l'agent"}))
    assert ok["status"] == "ok" and ok["via"] == "MCP"
    assert denied["code"] == "forbidden"
    assert draft["status"] == "draft_created" and draft["ticket"]["status"] == "brouillon"


def test_tools_refuse_without_identity():
    from src.agent.tools import get_equipment_history_mcp_tool

    res = json.loads(get_equipment_history_mcp_tool.invoke({"equipment_id": "PMP-101"}))
    assert res["status"] == "error"


def test_image_tool_rejects_paths_outside_data():
    from src.agent.tools import _safe_image_path

    with pytest.raises((ValueError, FileNotFoundError)):
        _safe_image_path("C:/Windows/win.ini")
