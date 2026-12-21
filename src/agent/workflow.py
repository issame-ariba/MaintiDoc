"""
Workflow agentique MaintiDoc (LangGraph) — utilisé par FastAPI (/ask, /analyze) et Streamlit.

                 ┌────────────┐
    START ─────▶ │ understand │  intention, catégorie, équipement, sanitisation anti-injection
                 └─────┬──────┘
                       ├── catégorie « Garantie » ──▶ warranty (outil LOCAL consulter_garantie) ──▶ respond
                       ▼  catégorie « Documentation et photo »
                 ┌────────────┐  RAG PGVector (texte) ou photo (Qwen2.5-VL + CLIP)
                 │ documents  │  -> réponse Qwen3 avec citations vérifiées (document + page)
                 └─────┬──────┘
          historique / ticket demandé et équipement connu ?
              non │                     │ oui
                  │               ┌────────────┐
                  │               │  history   │  MCP get_equipment_history
                  │               └─────┬──────┘
                  │               ┌────────────┐
                  │               │open_tickets│  MCP get_open_tickets (doublons)
                  │               └─────┬──────┘
                  │          ticket demandé ? │ oui
                  │               ┌────────────┐
                  │               │   draft    │  proposition au statut BROUILLON
                  │               └─────┬──────┘  (jamais validée par l'IA)
                  ▼                     ▼
                 ┌────────────────────────┐
                 │        respond         │ ── pas de brouillon ──▶ END
                 └───────────┬────────────┘
                             ▼ brouillon proposé
                 ┌────────────────────────┐  interrupt() : le workflow S'ARRÊTE et attend la
                 │      human_review      │  décision explicite de l'auteur (soumettre /
                 └───────────┬────────────┘  annuler / garder) -> resume(Command) -> END

Validation humaine : le ticket soumis suit ensuite le workflow
EN ATTENTE DE VALIDATION -> VALIDÉ / REFUSÉ (src/maintenance/tickets.py), décision
réservée à un responsable humain, puis ordre de travail via l'outil MCP create_ticket
(jeton d'approbation signé). L'IA ne soumet ni ne valide jamais d'elle-même.
"""

from __future__ import annotations

import re
import uuid
from functools import lru_cache
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.maintenance import tickets
from src.rag.chain import detect_equipment, page_text
from src.security.input_validator import detect_injection, sanitize_user_input

TICKET_RE = re.compile(r"\bticket|\bsignal(?:er|ement)|demande d'intervention|\bouvr(?:e|ir) un|"
                       r"bon de travail|cr[ée]er? une? (?:intervention|demande)", re.I)
WARRANTY_RE = re.compile(r"garantie|warranty|\bSAV\b|service apr[eè]s[- ]vente|sous contrat", re.I)
HISTORY_RE = re.compile(r"historique|derni[eè]res? interventions?|interventions? pass|history|"
                        r"tickets? (?:ouverts?|en cours)", re.I)


class TicketProposal(BaseModel):
    """Proposition structurée produite par Qwen3 (relue par l'humain avant soumission)."""

    title: str = Field(min_length=3, max_length=120)
    symptoms: str = Field(default="", max_length=1000)
    diagnosis: str = Field(default="", max_length=1500)
    probable_cause: str = Field(default="", max_length=1000)
    recommended_action: str = Field(default="", max_length=1500)
    priority: Literal["basse", "moyenne", "haute", "critique"] = "moyenne"


class WorkflowState(TypedDict, total=False):
    user: dict
    question: str
    image_path: str | None
    equipment_id: str | None
    intent: Literal["question", "history", "ticket", "garantie"]
    category: Literal["Documentation et photo", "Garantie"]
    warranty: dict
    answer: dict
    history: dict
    open_tickets: dict
    draft: dict
    review: dict
    final: str
    events: list[str]


def _ev(state: WorkflowState, msg: str) -> list[str]:
    return [*state.get("events", []), msg]


# ---------------------------------------------------------------------------
# Nœuds
# ---------------------------------------------------------------------------
def understand(state: WorkflowState) -> dict:
    q = (state.get("question") or "").strip()[:2000]
    injected = detect_injection(q)
    if injected:
        q = sanitize_user_input(q)
    if WARRANTY_RE.search(q) and not state.get("image_path"):
        intent = "garantie"
    elif TICKET_RE.search(q):
        intent = "ticket"
    elif HISTORY_RE.search(q):
        intent = "history"
    else:
        intent = "question"
    eq = state.get("equipment_id") or detect_equipment(q)
    category = "Garantie" if intent == "garantie" else "Documentation et photo"
    return {"question": q, "intent": intent, "category": category, "equipment_id": eq,
            "events": _ev(state, f"understand: intent={intent}, category={category}, equipment={eq}, "
                                 f"injection={injected}")}


def route_after_understand(state: WorkflowState) -> str:
    """Catégorie « Garantie » -> outil local ; « Documentation et photo » -> RAG multimodal."""
    return "warranty" if state["intent"] == "garantie" else "documents"


def warranty(state: WorkflowState) -> dict:
    """Outil LOCAL consulter_garantie (aucun appel MCP ni LLM)."""
    from src.maintenance.warranty import consulter_garantie

    if not state.get("equipment_id"):
        w = {"status": "error", "message": "Précisez l'identifiant de l'équipement (ex. PMP-101)."}
    else:
        try:
            w = consulter_garantie(state["user"], state["equipment_id"])
        except Exception as exc:
            w = {"status": "error", "message": str(exc)}
    return {"warranty": w, "events": _ev(state, f"warranty: consulter_garantie -> {w['status']}")}


def documents(state: WorkflowState, config) -> dict:
    llm = (config.get("configurable") or {}).get("llm")
    user = state["user"]
    try:
        if state.get("image_path"):
            from src.rag.photo import answer_photo

            ans = answer_photo(state["image_path"], user, state.get("question", ""), llm=llm)
        else:
            from src.rag.chain import answer_question

            ans = answer_question(state["question"], user, equipment_id=state.get("equipment_id"), llm=llm)
        answer = ans.model_dump()
        msg = f"documents: {len(ans.citations)} citations, grounded={ans.grounded}"
    except Exception as exc:                      # Ollama / base indisponible : réponse explicite
        answer = {"answer": f"⚠️ Recherche documentaire indisponible : {exc.__class__.__name__}: {exc}",
                  "citations": [], "documents": [], "images": [], "uncertainty": "elevee",
                  "needs_clarification": False, "grounded": False, "error": True}
        msg = f"documents: erreur {exc.__class__.__name__}"
    return {"answer": answer, "events": _ev(state, msg)}


def route_after_documents(state: WorkflowState) -> str:
    if state["intent"] in ("history", "ticket") and state.get("equipment_id") \
            and state["user"].get("role") in tickets.AUTHOR_ROLES:
        return "history"
    return "respond"


def history(state: WorkflowState) -> dict:
    from src.mcp import client as mcp

    res = mcp.safe_call(mcp.get_equipment_history, state["user"], state["equipment_id"])
    return {"history": res, "events": _ev(state, f"mcp.get_equipment_history: {res.get('status')}")}


def open_tickets(state: WorkflowState) -> dict:
    from src.mcp import client as mcp

    res = mcp.safe_call(mcp.get_open_tickets, state["user"], state["equipment_id"])
    return {"open_tickets": res, "events": _ev(state, f"mcp.get_open_tickets: {res.get('count', 0)} en cours")}


def route_after_tickets(state: WorkflowState) -> str:
    return "draft" if state["intent"] == "ticket" and not state["answer"].get("error") else "respond"


def _template(state: WorkflowState) -> TicketProposal:
    ans = state.get("answer", {})
    return TicketProposal(
        title=f"{state['equipment_id']} — {state['question'][:90]}"[:120],
        symptoms=state["question"][:1000],
        diagnosis=(ans.get("answer") or "")[:1500],
        probable_cause="À confirmer par le technicien sur site.",
        recommended_action="Inspection selon les pages citées du manuel constructeur, puis remise en service "
                           "après validation.")


def draft(state: WorkflowState, config) -> dict:
    """Proposition de ticket (Qwen3 structuré si disponible, sinon gabarit) — statut BROUILLON."""
    llm = (config.get("configurable") or {}).get("draft_llm")
    ans = state.get("answer", {})
    cites = "; ".join(f"{c.get('manufacturer')} {page_text(c.get('page'))}" for c in ans.get("citations", [])[:4])
    proposal = None
    try:
        if llm is None:
            from src.rag.chain import get_llm

            llm = get_llm()
        prompt = (
            "Tu prépares une PROPOSITION de ticket de maintenance en français, à partir uniquement des éléments "
            "ci-dessous. N'invente rien ; aucune commande d'équipement. Le diagnostic doit citer les sources "
            "(fabricant et page).\n"
            f"Équipement : {state['equipment_id']}\nSignalement : {state['question']}\n"
            f"Analyse documentaire : {(ans.get('answer') or '')[:1200]}\nSources : {cites or 'aucune'}\n"
            f"Historique : {str((state.get('history') or {}).get('interventions', []))[:800]}")
        proposal = llm.with_structured_output(TicketProposal, method="json_schema").invoke(prompt)
    except Exception:
        proposal = None
    proposal = proposal or _template(state)
    sources = [{"document": c.get("title"), "manufacturer": c.get("manufacturer"), "page": c.get("page"),
                "excerpt": c.get("excerpt")} for c in ans.get("citations", [])]
    try:
        t = tickets.create_ticket(
            state["user"], state["equipment_id"], title=proposal.title,
            description=f"Signalement : {state['question']}"[:2000], symptoms=proposal.symptoms,
            diagnosis=proposal.diagnosis, probable_cause=proposal.probable_cause,
            recommended_action=proposal.recommended_action, sources=sources, priority=proposal.priority,
            origin="agent_ia")
        duplicates = [x for x in (state.get("open_tickets") or {}).get("tickets", []) if x.get("id") != t["id"]]
        return {"draft": {**t, "possible_duplicates": duplicates},
                "events": _ev(state, f"draft: ticket #{t['id']} (brouillon)")}
    except Exception as exc:
        return {"draft": {"error": str(exc)}, "events": _ev(state, f"draft: refusé ({exc})")}


def respond(state: WorkflowState) -> dict:
    ans = state.get("answer", {})
    parts = [ans.get("answer", "")]
    w = state.get("warranty")
    if w:
        if w["status"] in ("sous_garantie", "expiree"):
            etat = "SOUS GARANTIE" if w["status"] == "sous_garantie" else "GARANTIE EXPIRÉE"
            parts.append(f"**Garantie {w['equipment_id']} ({w['name']}) : {etat}** — fournisseur {w['supplier']}, "
                         f"mise en service {w['commissioning_date']}, {w['duration_months']} mois, fin le "
                         f"{w['end_date']} ({w['days_remaining']} jours restants).\n\nExclusions : "
                         + "; ".join(w["exclusions"]) + f".\n\n➡️ {w['next_step']}\n\n_Source : outil local "
                         f"consulter_garantie — {w['data_origin']}._")
        else:
            parts.append(f"Garantie : {w['message']}")
    if ans.get("needs_clarification") and ans.get("clarification_question"):
        parts.append(f"❓ {ans['clarification_question']}")
    if state.get("intent") in ("history", "ticket"):
        if not state.get("equipment_id"):
            parts.append("Précisez l'identifiant de l'équipement (ex. PMP-101, CMP-204, BRG-301) pour consulter "
                         "l'historique ou préparer un ticket.")
        elif state["user"].get("role") not in tickets.AUTHOR_ROLES:
            parts.append("Votre rôle (lecture seule) ne permet pas de consulter l'historique ni de préparer "
                         "des tickets.")
    h = state.get("history")
    if h:
        if h.get("status") == "ok":
            items = [f"{i['date']} : {i['symptome']} → {i['action']}" for i in h.get("interventions", [])[:5]]
            parts.append(f"**Historique {state['equipment_id']} (MCP)** :\n- "
                         + ("\n- ".join(items) if items else "aucune intervention enregistrée"))
        else:
            parts.append(f"Historique indisponible : {h.get('message')}")
    t = state.get("open_tickets")
    if t and t.get("status") == "ok" and t.get("count"):
        parts.append(f"Tickets en cours sur {state['equipment_id']} : {t['count']}")
    d = state.get("draft")
    if d:
        if d.get("error"):
            parts.append(f"⛔ Proposition de ticket non créée : {d['error']}")
        else:
            parts.append(f"📝 **Proposition de ticket #{d['id']} créée au statut BROUILLON.** "
                         "Vérifiez-la dans l'onglet Tickets puis soumettez-la : un responsable humain la "
                         "validera ou la refusera. L'IA ne valide jamais ses propres propositions.")
    return {"final": "\n\n".join(p for p in parts if p), "events": _ev(state, "respond")}


REVIEW_ACTIONS = ("submit", "cancel", "keep")


def route_after_respond(state: WorkflowState) -> str:
    d = state.get("draft") or {}
    return "human_review" if d.get("id") and not d.get("error") else END


def human_review(state: WorkflowState) -> dict:
    """Point d'interruption : décision humaine explicite sur la proposition de l'agent."""
    d = state["draft"]
    decision = interrupt({
        "type": "ticket_review", "ticket_id": d["id"], "equipment_id": d.get("equipment_id"),
        "title": d.get("title"), "content_hash": d.get("content_hash"), "actions": list(REVIEW_ACTIONS),
        "message": "Relisez la proposition puis choisissez : soumettre pour validation, annuler ou garder en "
                   "brouillon. L'agent n'agit pas sans votre décision."})
    decision = decision if isinstance(decision, dict) else {"action": str(decision)}
    action = decision.get("action")
    user = state["user"]
    # La décision doit venir de l'utilisateur authentifié qui a lancé le workflow
    if (decision.get("email") or "").lower() != (user.get("email") or "").lower():
        review = {"action": action, "status": "refused", "message": "Décision émise par un autre utilisateur."}
    elif action not in REVIEW_ACTIONS:
        review = {"action": action, "status": "refused", "message": f"Action inconnue : {action}"}
    else:
        try:
            if action == "submit":
                t = tickets.submit_ticket(user, d["id"], "soumis après relecture (workflow agent)")
                msg = f"Ticket #{d['id']} soumis : {t['status_label']}. Un responsable humain décidera."
            elif action == "cancel":
                t = tickets.cancel_ticket(user, d["id"], "proposition de l'agent rejetée par l'auteur")
                msg = f"Proposition #{d['id']} annulée."
            else:
                t = tickets.get_ticket(user, d["id"])
                msg = f"Proposition #{d['id']} conservée en BROUILLON (modifiable dans l'onglet Tickets)."
            review = {"action": action, "status": "ok", "ticket_status": t["status"], "message": msg}
        except Exception as exc:
            review = {"action": action, "status": "error", "message": str(exc)}
    return {"review": review, "final": f"{state.get('final', '')}\n\n✅ {review['message']}"
            if review["status"] == "ok" else f"{state.get('final', '')}\n\n⛔ {review['message']}",
            "events": _ev(state, f"human_review: {action} -> {review['status']}")}


# ---------------------------------------------------------------------------
# Graphe
# ---------------------------------------------------------------------------
def build_workflow(checkpointer=None):
    g = StateGraph(WorkflowState)
    for name, fn in (("understand", understand), ("warranty", warranty), ("documents", documents),
                     ("history", history),
                     ("open_tickets", open_tickets), ("draft", draft), ("respond", respond),
                     ("human_review", human_review)):
        g.add_node(name, fn)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", route_after_understand, ["warranty", "documents"])
    g.add_edge("warranty", "respond")
    g.add_conditional_edges("documents", route_after_documents, ["history", "respond"])
    g.add_edge("history", "open_tickets")
    g.add_conditional_edges("open_tickets", route_after_tickets, ["draft", "respond"])
    g.add_edge("draft", "respond")
    g.add_conditional_edges("respond", route_after_respond, ["human_review", END])
    g.add_edge("human_review", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


@lru_cache(maxsize=1)
def get_workflow():
    from src.agent.checkpoint import get_checkpointer

    return build_workflow(get_checkpointer())


def _safe_user(user: dict) -> dict:
    return {k: user[k] for k in ("id", "email", "role", "is_active") if k in user}


def start(user: dict, question: str, image_path: str | None = None, *, thread_id: str | None = None,
          graph=None, llm=None, draft_llm=None) -> dict:
    graph = graph or get_workflow()
    thread_id = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id, "llm": llm, "draft_llm": draft_llm}}
    safe_user = _safe_user(user)
    graph.invoke({"user": safe_user, "question": question, "image_path": image_path, "events": []}, config)
    return _finish(graph, thread_id, config)


def _finish(graph, thread_id: str, config: dict) -> dict:
    """Résultat ; un fil terminé est effacé des points de reprise (il contient la question de l'utilisateur)."""
    out = _result(graph, thread_id, config)
    if out["status"] == "done":
        graph.checkpointer.delete_thread(thread_id)
    return out


def _result(graph, thread_id: str, config: dict) -> dict:
    snap = graph.get_state(config)
    values = snap.values
    pending = [i.value for t in snap.tasks for i in (t.interrupts or ())]
    return {"thread_id": thread_id, "status": "awaiting_human" if pending else "done",
            "interrupt": pending[0] if pending else None, "final": values.get("final"),
            "answer": values.get("answer"), "intent": values.get("intent"),
            "category": values.get("category"), "warranty": values.get("warranty"),
            "equipment_id": values.get("equipment_id"), "history": values.get("history"),
            "open_tickets": values.get("open_tickets"), "draft": values.get("draft"),
            "review": values.get("review"), "events": values.get("events", [])}


def resume(user: dict, thread_id: str, action: str, *, graph=None) -> dict:
    """Reprendre un workflow interrompu avec la décision explicite de l'utilisateur authentifié."""
    graph = graph or get_workflow()
    config = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(config)
    if not snap.next:
        raise ValueError("Aucun workflow en attente de décision pour ce fil.")
    if (snap.values.get("user") or {}).get("email") != user.get("email"):
        raise PermissionError("Seul l'utilisateur qui a lancé ce workflow peut décider de sa proposition.")
    # Droits ACTUELS de l'utilisateur, pas ceux enregistrés au lancement (le fil peut dater de plusieurs jours)
    graph.invoke(Command(resume={"action": action, "email": user.get("email")}, update={"user": _safe_user(user)}),
                 config)
    return _finish(graph, thread_id, config)


def mermaid() -> str:
    return build_workflow().get_graph().draw_mermaid()
