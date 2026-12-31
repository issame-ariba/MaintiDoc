import requests
import streamlit as st

from src.config import LLM_MODEL, OLLAMA_BASE_URL, VLM_MODEL
from src.ui.common import current_user

user = current_user()

st.title("État du système", anchor=False)
st.caption("Contrôles exécutés à la demande (pas un simple code HTTP 200).")

if st.button("Lancer les contrôles", icon=":material/play_arrow:", type="primary"):
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**PostgreSQL / PGVector**")
        try:
            from src.retrieval.hybrid import index_stats

            s = index_stats()
            st.success(f"{s['total_elements']} fragments du corpus actif", icon=":material/database:")
            st.dataframe(s["documents"], hide_index=True)
        except Exception as exc:
            st.error(f"{exc.__class__.__name__}: {exc}")
    with c2.container(border=True):
        st.markdown("**Ollama**")
        try:
            names = {m["name"] for m in requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5).json()["models"]}
            for m in (LLM_MODEL, VLM_MODEL):
                (st.success if m in names else st.error)(f"{m} : {'présent' if m in names else 'absent'}")
            st.caption(OLLAMA_BASE_URL)
        except Exception as exc:
            st.error(f"Ollama injoignable ({OLLAMA_BASE_URL}) : {exc.__class__.__name__}")
    with c3.container(border=True):
        st.markdown("**Serveur MCP**")
        try:
            from src.mcp import client as mcp

            tools = [t["name"] for t in mcp.list_tools()]
            st.success(f"{len(tools)} outils", icon=":material/hub:")
            st.write(tools)
            st.caption(mcp.MCP_URL)
        except Exception as exc:
            st.error(f"MCP indisponible : {exc.__class__.__name__}")
    with st.container(border=True):
        st.markdown("**Qdrant + BGE-M3** (3e liste de la recherche hybride)")
        from src.vectorstore import qdrant_bge

        q = qdrant_bge.health()
        if q.get("status") == "ok":
            st.success(f"{q['points']} passages · {q['embedding_model']} ({q['dimension']} dim.) · "
                       f"{'utilisé' if q['used_in_hybrid_search'] else 'non utilisé'} (mode {q['mode']})",
                       icon=":material/scatter_plot:")
        else:
            st.warning(f"Qdrant : {q.get('status')} — la recherche continue sans cette liste (mode {q.get('mode')}).")
        st.caption(q.get("url", ""))

st.divider()
st.subheader("Bot Discord", anchor=False)
st.caption("Associe votre compte Discord à votre identité MaintiDoc (les permissions restent vérifiées par "
           "l'API). Le code est à usage unique et expire après 10 minutes ; aucun mot de passe ne passe par Discord.")
if st.button("Générer un code de liaison", icon=":material/link:"):
    from src.api import auth as api_auth

    try:
        code, ttl = api_auth.create_link_code(user)
        st.success(f"Dans Discord, en message privé, envoyez au bot MaintiDoc : `/start {code}` "
                   f"(valable {ttl // 60} min).",
                   icon=":material/send:")
    except Exception as exc:
        st.error(f"Code indisponible : {exc}")
