"""
MaintiDoc — Interface Streamlit du RAG multimodal agentique.

Lancer :  streamlit run app.py
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import requests
import streamlit as st

from src.config import (
    DEFAULT_PDF,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    PDF_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    QUERY_IMAGES_DIR,
    VLM_MODEL,
)

st.set_page_config(page_title="MaintiDoc — RAG multimodal agentique", page_icon="📄", layout="wide")


# ---------------------------------------------------------------- ressources
@st.cache_resource(show_spinner="Chargement du modèle CLIP…")
def load_embedder():
    from src.embeddings.clip_embedder import get_embedder
    return get_embedder()


@st.cache_resource(show_spinner="Connexion à la base vectorielle…")
def load_store():
    from src.vectorstore.stores import get_store
    return get_store()


def ollama_models() -> list[str]:
    try:
        tags = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3).json()
        return [m["name"] for m in tags.get("models", [])]
    except Exception:
        return []


def save_query_image(uploaded) -> str:
    QUERY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded.name).suffix.lower() or ".png"
    path = QUERY_IMAGES_DIR / f"{uuid.uuid4().hex[:10]}{suffix}"
    path.write_bytes(uploaded.getvalue())
    return path.relative_to(PROJECT_ROOT).as_posix()


def abs_path(p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


# ---------------------------------------------------------------- état
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", str(uuid.uuid4()))

store = load_store()
models = ollama_models()

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.title("📄 MaintiDoc")
    st.caption("RAG multimodal agentique — CLIP · LangGraph · Qwen (Ollama)")

    st.subheader("1. Document")
    uploaded_pdf = st.file_uploader("Charger un PDF", type=["pdf"])
    describe = st.checkbox("Décrire les images avec le VLM", value=True,
                           help=f"{VLM_MODEL} génère une description indexée de chaque figure.")
    force = st.checkbox("Forcer la réindexation", value=False)
    col1, col2 = st.columns(2)
    run_upload = col1.button("Indexer", disabled=uploaded_pdf is None, width="stretch")
    run_default = col2.button("PDF d'exemple", width="stretch",
                              help="Attention Is All You Need")

    if run_upload or run_default:
        if run_upload:
            PDF_DIR.mkdir(parents=True, exist_ok=True)
            pdf_path = PDF_DIR / Path(uploaded_pdf.name).name
            pdf_path.write_bytes(uploaded_pdf.getvalue())
        else:
            pdf_path = DEFAULT_PDF
        load_embedder()
        from src.indexing.indexer import index_pdf
        with st.status(f"Indexation de {pdf_path.name}…", expanded=True) as status:
            summary = index_pdf(pdf_path, force=force, describe_images=describe,
                                progress=st.write)
            status.update(label="Indexation terminée ✅", state="complete")
        st.json(summary, expanded=False)

    st.subheader("2. Base vectorielle")
    st.write(f"**{store.backend}** — {store.count()} éléments")
    for doc in store.list_documents():
        st.caption(f"• {doc['pdf']} ({doc['elements']} éléments) — `{doc['document_id'][:12]}…`")

    st.subheader("3. Agent")
    if not models:
        st.error(f"Ollama injoignable sur {OLLAMA_BASE_URL}")
    llm_options = [m for m in models if "vl" not in m] or [LLM_MODEL]
    llm = st.selectbox("LLM (cerveau)", llm_options,
                       index=llm_options.index(LLM_MODEL) if LLM_MODEL in llm_options else 0)
    reasoning = st.toggle("Afficher le raisonnement du LLM (plus lent)", value=False)
    show_trace = st.toggle("Afficher la trace ReAct", value=True)
    if st.button("Nouvelle conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# ---------------------------------------------------------------- rendu trace
def render_step(step: dict) -> None:
    if step["kind"] == "reasoning":
        st.markdown(f"🧠 **Raisonnement** · {step['t']} s")
        st.caption(step["text"][:1500])
    elif step["kind"] == "action":
        st.markdown(f"🛠️ **Action** · {step['t']} s → `{step['tool']}`")
        st.code(json.dumps(step["args"], ensure_ascii=False, indent=1), language="json")
    elif step["kind"] == "observation":
        sources = step["data"].get("sources")
        st.markdown(f"👁️ **Observation** · {step['t']} s ← `{step['tool']}`")
        if sources is None:
            st.caption(json.dumps(step["data"], ensure_ascii=False)[:1200])
        else:
            st.dataframe(
                [{"ref": s["ref"], "type": s["type"], "page": s["page"],
                  "similarité": s["similarite"],
                  "extrait": (s.get("contenu") or s.get("description_vlm") or "")[:160]}
                 for s in sources],
                hide_index=True, width="stretch",
            )


def render_images(images: list[str]) -> None:
    files = [abs_path(i) for i in images if abs_path(i) and abs_path(i).is_file()]
    if files:
        st.markdown("**Figures retrouvées**")
        cols = st.columns(min(3, len(files)))
        for col, f in zip(cols * 3, files):
            col.image(str(f), caption=f.name, width="stretch")


# ---------------------------------------------------------------- onglets
tab_agent, tab_search, tab_content = st.tabs(
    ["💬 Agent RAG", "🔎 Recherche multimodale", "🗂️ Contenu extrait"]
)

with tab_agent:
    if store.count() == 0:
        st.info("La base est vide : indexez un PDF depuis la barre latérale.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("image"):
                st.image(str(abs_path(msg["image"])), width=260)
            if msg.get("steps") and show_trace:
                with st.expander("Trace ReAct", expanded=False):
                    for step in msg["steps"]:
                        if step["kind"] != "answer":
                            render_step(step)
            st.markdown(msg["content"])
            render_images(msg.get("images", []))

    query_image = st.file_uploader("Joindre une image à la question (facultatif)",
                                   type=["png", "jpg", "jpeg", "webp"], key="query_image")
    question = st.chat_input("Posez votre question sur le document…")

    if question:
        image_rel = save_query_image(query_image) if query_image else None
        st.session_state.messages.append({"role": "user", "content": question, "image": image_rel})
        with st.chat_message("user"):
            if image_rel:
                st.image(str(abs_path(image_rel)), width=260)
            st.markdown(question)

        from src.agent.graph import stream_agent
        load_embedder()
        steps, images, answer = [], [], ""
        with st.chat_message("assistant"):
            with st.status("L'agent réfléchit…", expanded=show_trace) as status:
                try:
                    for step in stream_agent(question, image_rel,
                                             thread_id=st.session_state.thread_id,
                                             model=llm, reasoning=reasoning):
                        steps.append(step)
                        if step["kind"] == "answer":
                            answer = step["text"]
                        else:
                            if show_trace:
                                render_step(step)
                            if step["kind"] == "action":
                                status.update(label=f"Appel de l'outil {step['tool']}…")
                            if step["kind"] == "observation":
                                for s in step["data"].get("sources", []):
                                    if s.get("type") == "image" and s.get("image") not in images:
                                        images.append(s["image"])
                    n_calls = sum(s["kind"] == "action" for s in steps)
                    status.update(label=f"Terminé — {n_calls} appel(s) d'outil", state="complete",
                                  expanded=False)
                except Exception as error:
                    status.update(label="Erreur", state="error")
                    answer = f"⚠️ Erreur pendant l'exécution de l'agent : {error}"
            st.markdown(answer)
            render_images(images)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "steps": steps, "images": images}
        )

with tab_search:
    st.markdown("Recherche par **similarité cosinus** dans l'espace commun CLIP, "
                "sans LLM : requête texte **ou** image.")
    mode = st.radio("Type de requête", ["Texte", "Image"], horizontal=True)
    c1, c2 = st.columns([3, 1])
    filtre = c2.selectbox("Résultats", ["tous", "texte", "image", "tableau"])
    k = c2.slider("k", 1, 15, 5)
    query_text, query_img = None, None
    if mode == "Texte":
        query_text = c1.text_input("Requête (en anglais de préférence)",
                                   "scaled dot-product attention diagram")
    else:
        query_img = c1.file_uploader("Image requête", type=["png", "jpg", "jpeg", "webp"])

    if st.button("Rechercher", type="primary") and (query_text or query_img):
        from PIL import Image

        from src.retrieval.search import rechercher
        load_embedder()
        results = rechercher(texte=query_text or None,
                             image=Image.open(query_img) if query_img else None,
                             type_resultat=filtre, k=k)
        if not results:
            st.warning("Aucun résultat.")
        for rank, r in enumerate(results, start=1):
            with st.container(border=True):
                st.markdown(f"**{rank}. {r['type'].upper()}** · {r['pdf']} · page {r['page']} · "
                            f"similarité cosinus **{r['similarity']:.3f}**"
                            + (f" · via `{r['match']}`" if r["type"] == "image" else ""))
                if r["type"] == "image":
                    ci, ct = st.columns([1, 2])
                    ci.image(r["image"], width="stretch")
                    ct.caption(r["description"] or "(pas de description VLM)")
                else:
                    st.write(r["document"])
                    if r["type"] == "tableau" and r["image"]:
                        st.image(r["image"])

with tab_content:
    manifests = sorted(PROCESSED_DIR.glob("*/manifest.json"))
    if not manifests:
        st.info("Aucun document extrait pour l'instant.")
    for mf in manifests:
        data = json.loads(mf.read_text(encoding="utf-8"))
        with st.expander(f"{data['pdf']} — {len(data['pages'])} pages, "
                         f"{len(data['images'])} images, {len(data['tables'])} tableaux"):
            st.markdown("**Images extraites**")
            from src.multimodal.image_describer import CACHE_FILE, cache_key
            cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.is_file() else {}
            for img in data["images"]:
                ci, ct = st.columns([1, 2])
                ci.image(img["path"], caption=f"page {img['page']} — {img['filename']}")
                if img.get("caption"):
                    ct.markdown(f"**Légende :** {img['caption']}"
                                + (f" _(partie {img['position']})_" if img.get("position") else ""))
                ct.caption(cache.get(cache_key(img["path"]), "(pas de description VLM)"))
            st.markdown("**Tableaux détectés**")
            for tb in data["tables"]:
                st.caption(f"Page {tb['page']}")
                st.image(tb["preview"])
                st.markdown(Path(tb["path"]).read_text(encoding="utf-8"))
