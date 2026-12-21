import streamlit as st
from PIL import Image

from src.retrieval import hybrid
from src.ui.common import current_user, page_label, render_image

user = current_user()

st.title("Recherche documentaire", anchor=False)
st.caption("Recherche sans LLM dans l'index PGVector partagé : hybride CLIP + plein texte PostgreSQL, ou visuelle "
           "(image → figures). Chaque résultat indique le document et la page exacte.")

mode = st.segmented_control("Type de recherche", ["Texte", "Image"], default="Texte", required=True, key="search_mode")
FAB = {"": "Automatique", "pumps": "Grundfos (pompes)", "compressors": "Atlas Copco (air comprimé)",
       "bearings": "SKF (roulements)"}

with st.form("search_form"):
    c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    fam = c2.selectbox("Document", list(FAB), format_func=FAB.get)
    k = c3.number_input("Résultats", 1, 15, 6)
    if mode == "Texte":
        query = c1.text_input("Requête (français ou anglais)", "maintenance préventive pompe centrifuge")
        upload = None
    else:
        upload = c1.file_uploader("Image requête", type=["png", "jpg", "jpeg", "webp"])
        query = None
    go = st.form_submit_button("Rechercher", icon=":material/search:", type="primary")

if go:
    families = [fam] if fam else None
    try:
        if mode == "Texte" and query:
            res = hybrid.search(query, user["role"], k=int(k), families=families)
            st.caption(f"Requête anglaise : `{res.query_en}` · documents : {', '.join(res.documents)} · "
                       f"{res.timings_ms.get('total_ms')} ms")
            figs = hybrid.image_search(user["role"], query=res.query_en, k=3, families=families)
            for i, s in enumerate(res.sources, 1):
                with st.container(border=True):
                    st.markdown(f"**{i}. {s['manufacturer']} — {s['title']}** · **{page_label(s)}** · {s['type']} · "
                                f"score RRF {s['score']:.4f}")
                    st.write(s["text"])
                    if s["type"] == "tableau" and s.get("image"):
                        render_image(s["image"], f"Tableau page {s['page']}", width="content")
            if figs:
                st.markdown("**Figures proches (CLIP texte → image)**")
                cols = st.columns(len(figs))
                for col, f in zip(cols, figs):
                    with col:
                        render_image(f["image"], f"{f['manufacturer']} p. {f['page']} ({f['score']:.3f})")
        elif upload is not None:
            img = Image.open(upload).convert("RGB")
            hits = hybrid.image_search(user["role"], image_path=img, k=int(k), families=families or [])
            if not hits:
                st.warning("Aucune figure trouvée.")
            cols = st.columns(3)
            for i, h in enumerate(hits):
                with cols[i % 3]:
                    render_image(h["image"], f"{h['manufacturer']} p. {h['page']} — similarité {h['score']:.3f}")
                    if h.get("caption"):
                        st.caption(h["caption"][:200])
        else:
            st.warning("Saisissez une requête ou joignez une image.")
    except Exception as exc:
        st.error(f"Recherche impossible : {exc.__class__.__name__}: {exc}")
