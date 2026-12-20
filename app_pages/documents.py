import json

import streamlit as st

from src.config import PROCESSED_DIR
from src.corpus import load_active_documents
from src.ui.common import current_user, render_image

user = current_user()

st.title("Corpus documentaire", anchor=False)
st.caption("Corpus actif limité à trois manuels officiels vérifiés (SHA-256). Le PDF « Attention is all you need » "
           "est archivé et exclu de la recherche.")


@st.cache_data(ttl=300)
def stats():
    from src.retrieval.hybrid import index_stats

    return index_stats()


try:
    idx = stats()
    counts = {d["pdf"]: d["elements"] for d in idx["documents"]}
    st.metric("Fragments indexés (PGVector)", f"{idx['total_elements']:,}".replace(",", " "), border=True)
except Exception as exc:
    counts = {}
    st.error(f"Index PGVector indisponible : {exc}")

docs = load_active_documents()
st.dataframe([{"fabricant": d["manufacturer"], "titre": d["title"], "version": d["version"], "pages": d["page_count"],
               "fragments": counts.get(d["filename"], 0), "langue": d["language"], "source": d["source_url"]}
              for d in docs], hide_index=True, column_config={"source": st.column_config.LinkColumn("source")})

with st.expander("Charger un PDF technique (analyse d'extraction, hors corpus actif)", icon=":material/upload_file:"):
    st.caption("Le PDF est analysé avec le même pipeline que le corpus (LlamaIndex PDFReader + PyMuPDF : texte, "
               "images, tableaux, OCR local si une page est scannée). Il n'est PAS ajouté au corpus actif, limité "
               "aux trois manuels vérifiés : l'ajout passe par le manifeste et une réindexation contrôlée.")
    if user["role"] != "responsable":
        st.info("Réservé au rôle responsable.", icon=":material/lock:")
    else:
        up = st.file_uploader("PDF (20 Mo max)", type=["pdf"], key="pdf_upload")
        if up is not None and st.button("Analyser le PDF", icon=":material/science:"):
            import hashlib

            from src.config import DATA_DIR
            from src.ingestion.extract_pdf import extract_pdf

            data = up.getvalue()
            if len(data) > 20 * 2**20 or not data.startswith(b"%PDF"):
                st.error("Fichier refusé : PDF valide de 20 Mo maximum attendu.")
            else:
                digest = hashlib.sha256(data).hexdigest()[:16]
                work = DATA_DIR / "uploads" / "pdf_preview" / digest
                work.mkdir(parents=True, exist_ok=True)
                (work / "document.pdf").write_bytes(data)        # nom serveur, jamais celui du client
                with st.spinner("Extraction en cours…"):
                    try:
                        m = extract_pdf(work / "document.pdf", work / "extrait")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Pages", len(m["pages"]))
                        c2.metric("Images", len(m["images"]))
                        c3.metric("Tableaux", len(m["tables"]))
                        st.caption(f"Pages vides (OCR nécessaire) : {m['empty_pages'] or 'aucune'} · "
                                   f"documents LlamaIndex : {m['llamaindex_documents']}")
                        first = work / "extrait" / "pages" / "page_001.txt"
                        if first.is_file():
                            st.text(first.read_text(encoding="utf-8")[:1500])
                        for img in m["images"][:4]:
                            render_image(img.get("path"), f"page {img.get('page')}", width=220)
                    except Exception as exc:
                        st.error(f"Extraction impossible : {exc.__class__.__name__}: {exc}")

choice = st.selectbox("Explorer le contenu extrait", [d["filename"] for d in docs],
                      format_func=lambda f: next(d["manufacturer"] for d in docs if d["filename"] == f))
manifest_path = PROCESSED_DIR / choice.removesuffix(".pdf") / "manifest.json"
if not manifest_path.is_file():
    st.warning("Contenu extrait introuvable pour ce document.")
    st.stop()
data = json.loads(manifest_path.read_text(encoding="utf-8"))
images, tables = data.get("images", []), data.get("tables", [])
view = st.segmented_control("Afficher", ["Images", "Tableaux", "Texte d'une page"], default="Images", required=True)
if view == "Images":
    st.caption(f"{len(images)} images extraites")
    page_size = 12
    pg = st.number_input("Page de résultats", 1, max(1, -(-len(images) // page_size)), 1)
    cols = st.columns(4)
    for i, img in enumerate(images[(pg - 1) * page_size: pg * page_size]):
        with cols[i % 4]:
            render_image(img.get("path"), f"page {img.get('page')}")
elif view == "Tableaux":
    st.caption(f"{len(tables)} tableaux détectés")
    sel = st.selectbox("Tableau", range(len(tables)), format_func=lambda i: f"page {tables[i]['page']} — "
                                                                            f"{tables[i].get('filename', '')}") \
        if tables else None
    if sel is not None:
        render_image(tables[sel].get("preview"), f"Tableau page {tables[sel]['page']}", width="content")
        from src.utils.paths import existing_project_file

        md = existing_project_file(tables[sel].get("path"))
        st.markdown(md.read_text(encoding="utf-8") if md else "_Fichier Markdown du tableau introuvable._")
else:
    n = st.number_input("Numéro de page (PDF)", 1, int(next(d["page_count"] for d in docs if d["filename"] == choice)), 1)
    f = PROCESSED_DIR / choice.removesuffix(".pdf") / "pages" / f"page_{int(n):03d}.txt"
    st.text(f.read_text(encoding="utf-8") if f.is_file() else "Page introuvable.")
