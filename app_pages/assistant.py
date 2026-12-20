import uuid
from pathlib import Path

import streamlit as st

from src.config import LLM_MODEL, PROJECT_ROOT, QUERY_IMAGES_DIR, VLM_MODEL
from src.maintenance import conversations
from src.ui.common import current_user, render_answer, render_draft, render_image

user = current_user()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", uuid.uuid4().hex)

st.title("Assistant de maintenance", anchor=False)
st.caption(f"Réponses fondées sur les manuels Grundfos, Atlas Copco et SKF · {LLM_MODEL} / {VLM_MODEL} via Ollama. "
           "MaintiDoc ne pilote aucun équipement.")

MODES = {"workflow": "Réponse sourcée (workflow LangGraph)", "agent": "Agent autonome ReAct (outils + MCP)",
         "middleware": "Agent LangChain create_agent (middlewares)"}
with st.container(horizontal=True, vertical_alignment="bottom"):
    mode = st.segmented_control("Mode", list(MODES), format_func=MODES.get, default="workflow", key="chat_mode",
                                required=True)
    if st.button("Nouvelle conversation", icon=":material/add_comment:"):
        st.session_state.messages = []
        st.session_state.thread_id = uuid.uuid4().hex
        st.rerun()

with st.expander("Exemples de questions", icon=":material/lightbulb:"):
    st.markdown(
        "- Quelles sont les principales opérations de maintenance préventive d'une pompe centrifuge Grundfos ?\n"
        "- Comment évacuer les condensats d'une installation d'air comprimé Atlas Copco ?\n"
        "- Comment monter un roulement par chauffage selon SKF ?\n"
        "- Historique de l'équipement PMP-101\n"
        "- Ouvrir un ticket pour PMP-101 : fuite au niveau de la garniture mécanique")


def save_upload(uploaded) -> str:
    QUERY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = QUERY_IMAGES_DIR / f"{uuid.uuid4().hex[:12]}{Path(uploaded.name).suffix.lower() or '.png'}"
    path.write_bytes(uploaded.getvalue())
    return path.relative_to(PROJECT_ROOT).as_posix()


def show_message(msg: dict) -> None:
    if msg.get("image"):
        render_image(msg["image"], "Photo jointe", width=260)
    if msg.get("trace"):
        with st.expander("Étapes de l'agent", icon=":material/account_tree:"):
            for line in msg["trace"]:
                st.caption(line)
    st.markdown(msg["content"])
    if msg.get("answer"):
        render_answer(msg["answer"])
    if msg.get("draft"):
        render_draft(msg["draft"])
    if msg.get("sources"):
        with st.expander(f"Sources consultées par l'agent ({len(msg['sources'])})", icon=":material/menu_book:"):
            st.dataframe([{"fabricant": s.get("manufacturer"), "document": s.get("pdf"), "page": s.get("page"),
                           "type": s.get("type"), "extrait": (s.get("contenu") or s.get("description_vlm") or "")[:200]}
                          for s in msg["sources"]], hide_index=True)
    for img in msg.get("figures", [])[:4]:
        render_image(img, "Figure retrouvée", width=320)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        show_message(msg)

# Workflow LangGraph interrompu (interrupt) : décision humaine explicite sur la proposition
pending = st.session_state.get("pending_review")
if pending:
    with st.container(border=True):
        st.markdown(f"**:material/pan_tool: Décision requise — proposition #{pending['ticket_id']} "
                    f"({pending['equipment_id']})** : {pending['title']}")
        st.caption("Le workflow de l'agent est en pause (interrupt LangGraph) : rien n'est soumis sans votre "
                   "décision. Une fois soumis, seul un responsable humain peut valider.")
        labels = {"submit": ("Soumettre pour validation", ":material/send:"),
                  "keep": ("Garder en brouillon", ":material/edit_note:"),
                  "cancel": ("Annuler la proposition", ":material/delete:")}
        with st.container(horizontal=True):
            for action, (label, icon) in labels.items():
                if st.button(label, key=f"review_{action}", icon=icon, type="primary" if action == "submit"
                             else "secondary"):
                    from src.agent import workflow

                    try:
                        r = workflow.resume(user, pending["thread_id"], action)
                        text = (r.get("review") or {}).get("message", "Décision enregistrée.")
                    except Exception as exc:
                        text = f"⚠️ Décision non appliquée : {exc}"
                    st.session_state.pop("pending_review", None)
                    st.session_state.messages.append({"role": "assistant", "content": text})
                    conversations.save_message(user["email"], st.session_state.thread_id, "assistant", text, {})
                    st.rerun()

photo = st.file_uploader("Joindre une photo d'équipement (facultatif)", type=["png", "jpg", "jpeg", "webp"],
                         key="photo")
question = st.chat_input("Question sur les pompes, compresseurs ou roulements…", submit_mode="disable")

if question:
    image_rel = save_upload(photo) if photo else None
    user_msg = {"role": "user", "content": question, "image": image_rel}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        show_message(user_msg)
    conversations.save_message(user["email"], st.session_state.thread_id, "user", question, {"image": image_rel})

    with st.chat_message("assistant"):
        reply: dict = {"role": "assistant"}
        if mode == "workflow":
            with st.status("Analyse de la demande…", expanded=False) as status:
                try:
                    from src.agent import workflow

                    status.update(label="Recherche dans PGVector et génération par Qwen3…")
                    r = workflow.start(user, question, image_rel)  # un état neuf par question
                    reply.update(content=r["final"] or "", answer=r.get("answer"), draft=r.get("draft"),
                                 trace=r.get("events", []))
                    if r["status"] == "awaiting_human":
                        st.session_state["pending_review"] = {
                            "thread_id": r["thread_id"], "ticket_id": r["interrupt"]["ticket_id"],
                            "equipment_id": r["interrupt"]["equipment_id"], "title": r["interrupt"]["title"]}
                    status.update(label="Réponse prête", state="complete")
                except Exception as exc:
                    status.update(label="Erreur", state="error")
                    reply["content"] = f"⚠️ Erreur pendant le traitement : {exc.__class__.__name__}: {exc}"
        elif mode == "middleware":
            with st.status("Agent LangChain (create_agent + middlewares)…", expanded=False) as status:
                try:
                    from src.agent import middleware_agent

                    out = middleware_agent.ask(question, user)
                    trace = [f"🛠️ appel de {n}" for n in out["tool_calls"]] + \
                            [f"⚠️ {e[:160]}" for e in out["tool_errors"]]
                    reply.update(content=out["answer"] or "_(aucune réponse)_", trace=trace)
                    status.update(label=f"Terminé — {len(out['tool_calls'])} appel(s) d'outil", state="complete")
                except Exception as exc:
                    status.update(label="Erreur", state="error")
                    reply["content"] = f"⚠️ Erreur de l'agent : {exc.__class__.__name__}: {exc}"
        else:
            trace, sources, figures, answer = [], [], [], ""
            with st.status("L'agent raisonne…", expanded=True) as status:
                try:
                    from src.agent.graph import stream_agent

                    for step in stream_agent(question, image_rel, thread_id=st.session_state.thread_id,
                                             model=LLM_MODEL, user=user):
                        if step["kind"] == "action":
                            line = f"🛠️ {step['t']} s — appel de {step['tool']}({step['args']})"
                            status.update(label=f"Outil : {step['tool']}")
                            st.caption(line)
                            trace.append(line)
                        elif step["kind"] == "observation":
                            data = step["data"]
                            for s in data.get("sources", []):
                                sources.append(s)
                                if s.get("type") == "image" and s.get("image"):
                                    figures.append(s["image"])
                            line = f"👁️ {step['t']} s — résultat de {step['tool']} : " + (
                                f"{len(data['sources'])} source(s)" if "sources" in data
                                else str(data.get("status") or data.get("erreur") or "ok"))
                            st.caption(line)
                            trace.append(line)
                        elif step["kind"] == "answer":
                            answer = step["text"]
                    status.update(label=f"Terminé — {sum('appel de' in t for t in trace)} appel(s) d'outil",
                                  state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Erreur", state="error")
                    answer = f"⚠️ Erreur de l'agent : {exc.__class__.__name__}: {exc}"
            reply.update(content=answer or "_(aucune réponse)_", trace=trace, sources=sources,
                         figures=list(dict.fromkeys(figures)))
        show_message({**reply, "trace": None})
    st.session_state.messages.append(reply)
    conversations.save_message(user["email"], st.session_state.thread_id, "assistant", reply["content"],
                               {k: reply.get(k) for k in ("answer", "draft", "trace", "sources", "figures")})
    if st.session_state.get("pending_review"):
        st.rerun()                                     # afficher les boutons de décision
