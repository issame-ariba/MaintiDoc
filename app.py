"""
MaintiDoc — assistant intelligent de maintenance industrielle (interface Streamlit).

Lancer : streamlit run app.py   (Docker : http://localhost:8502)

Même base documentaire (PGVector), même workflow LangGraph et même serveur MCP
que l'API FastAPI (http://localhost:8002/docs).
"""

from __future__ import annotations

import uuid

import streamlit as st

st.set_page_config(page_title="MaintiDoc — assistant de maintenance", page_icon=":material/build:", layout="wide")

from src.security.auth import get_current_user, render_sidebar_auth, require_auth  # noqa: E402

if not require_auth():
    st.stop()



@st.cache_resource
def _warm_up() -> None:
    """Une fois par serveur : modèles et index chargés avant la première question."""
    from src.retrieval import hybrid

    hybrid.warm_up()


_warm_up()
user = get_current_user()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", uuid.uuid4().hex)

pages = {
    "Assistant": [
        st.Page("app_pages/assistant.py", title="Assistant IA", icon=":material/smart_toy:", default=True,
                help="Questions techniques avec réponses sourcées (document et page), analyse de photo, "
                     "historique et proposition de ticket via l'agent LangGraph."),
        st.Page("app_pages/search.py", title="Recherche documentaire", icon=":material/search:",
                help="Recherche hybride (CLIP + plein texte) ou visuelle dans les trois manuels, sans LLM."),
        st.Page("app_pages/conversations.py", title="Conversations", icon=":material/forum:",
                help="Historique de vos conversations avec l'assistant ; rouvrir une conversation."),
    ],
    "Maintenance": [
        st.Page("app_pages/tickets.py", title="Tickets", icon=":material/assignment:",
                help="Préparer, soumettre et (responsables) valider ou refuser les tickets d'intervention."),
        st.Page("app_pages/history.py", title="Historique des interventions", icon=":material/history:",
                help="Interventions passées par équipement (serveur MCP) et enregistrement d'une intervention."),
    ],
    "Système": [
        st.Page("app_pages/documents.py", title="Corpus documentaire", icon=":material/library_books:",
                help="Les trois manuels actifs, leurs métadonnées, images et tableaux extraits."),
        st.Page("app_pages/system.py", title="État du système", icon=":material/monitor_heart:",
                help="Contrôles réels : PostgreSQL/PGVector, Ollama (Qwen3, Qwen2.5-VL), serveur MCP."),
    ],
}

with st.sidebar:
    st.markdown("### :material/build: MaintiDoc")
    st.caption("Grundfos CR · Atlas Copco · SKF — Qwen3 · Qwen2.5-VL · CLIP · LangGraph · MCP")
render_sidebar_auth()

page = st.navigation(pages, position="sidebar")
page.run()
