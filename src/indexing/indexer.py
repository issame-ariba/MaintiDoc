"""
Étape 3 — Indexation multimodale d'un PDF dans la base vectorielle.

Pipeline : PDF -> extraction (texte/images/tableaux) -> CLIP -> base vectorielle

Types d'éléments indexés (métadonnée "type") :
    texte              fragment de texte d'une page      (embedding texte CLIP)
    tableau            fragment d'un tableau (Markdown)  (embedding texte CLIP)
    image              image extraite du PDF             (embedding image CLIP)
    description_image  description de l'image par le VLM (embedding texte CLIP)

L'identifiant de document est le SHA-256 du fichier PDF : si le même PDF est
réindexé, ses anciens éléments sont supprimés avant d'insérer les nouveaux ;
s'il est déjà présent, l'indexation est sautée (sauf force=True).

Usage :
    python -m src.indexing.indexer [chemin.pdf] [--force] [--no-descriptions]

Sans ``chemin.pdf``, seuls les documents vérifiés du manifeste actif sont indexés.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Callable, Mapping

from llama_index.core.schema import Document

from src.config import DEFAULT_PDF, PDF_DIR
from src.corpus import corpus_pdf_path, load_active_documents
from src.embeddings.clip_embedder import get_embedder
from src.ingestion.extract_pdf import extract_pdf
from src.utils.paths import project_path_for_metadata, resolve_project_path
from src.vectorstore.stores import get_store


def compute_document_id(pdf_path: str | Path) -> str:
    """Identifiant stable lié au contenu du PDF (et non à son nom)."""
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:24]


def rel(path: str | Path) -> str:
    """Chemin relatif au projet (portable d'une machine à l'autre)."""
    return project_path_for_metadata(path)


def index_pdf(
    pdf_path: str | Path = DEFAULT_PDF,
    force: bool = False,
    describe_images: bool = True,
    progress: Callable[[str], None] = print,
    backend: str | None = None,
    document_metadata: Mapping[str, object] | None = None,
) -> dict:
    """Extraire puis indexer un PDF. Retourne un résumé de l'indexation."""
    start = time.perf_counter()
    pdf_path = resolve_project_path(pdf_path)
    if pdf_path is None or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable ou non résolvable : {pdf_path}")
    store = get_store(backend)
    document_id = compute_document_id(pdf_path)

    if document_metadata:
        is_indexed = store.has_corpus_document(document_id, str(document_metadata["document_id"]))
    else:
        is_indexed = store.has_document(document_id)
    if is_indexed and not force:
        progress(f"Document déjà indexé ({document_id}) — indexation sautée.")
        return {"document_id": document_id, "pdf": pdf_path.name, "skipped": True}

    # 1. Extraction
    progress("Extraction du texte, des images et des tableaux…")
    manifest = extract_pdf(pdf_path)

    progress("Chargement du modèle CLIP…")
    embedder = get_embedder()

    base = {"document_id": document_id, "pdf": pdf_path.name}
    if document_metadata:
        base.update({
            key: value
            for key, value in document_metadata.items()
            if value is not None and key not in {"document_id", "path", "download_url"}
        })
        base["corpus_document_id"] = document_metadata["document_id"]
    ids, docs, metas, vectors = [], [], [], []

    # 2. Texte : Documents LlamaIndex par page découpés pour CLIP
    progress("Découpage et encodage du texte (LlamaIndex + CLIP)…")
    text_ids, text_docs, text_metas = [], [], []
    loader_name = manifest.get("loader", "llama_index.readers.file.PDFReader")
    output_dir = resolve_project_path(manifest["output_dir"])
    if output_dir is None:
        raise FileNotFoundError(f"Dossier extrait introuvable : {manifest['output_dir']}")
    for page in manifest["pages"]:
        page_file = output_dir / "pages" / f"page_{page['page']:03d}.txt"
        llama_doc = Document(
            text=page_file.read_text(encoding="utf-8"),
            metadata={
                **base,
                "type": "texte",
                "page": page["page"],
                "source": rel(page_file),
                "loader": loader_name,
            },
        )
        for i, chunk in enumerate(embedder.chunk_text(llama_doc.text)):
            text_ids.append(f"{document_id}:texte:{page['page']}:{i}")
            text_docs.append(chunk)
            text_metas.append({**llama_doc.metadata, "fragment": i})

    # 3. Tableaux : fragments du Markdown (l'en-tête est répété pour garder le contexte)
    for table in manifest["tables"]:
        table_path = resolve_project_path(table["path"])
        preview_path = resolve_project_path(table["preview"])
        if table_path is None or not table_path.is_file():
            raise FileNotFoundError(f"Tableau extrait introuvable : {table['path']}")
        header = f"Table on page {table['page']}: "
        for i, chunk in enumerate(embedder.chunk_text(table_path.read_text(encoding="utf-8"))):
            text_ids.append(f"{document_id}:tableau:{table_path.stem}:{i}")
            text_docs.append(header + chunk)
            text_metas.append({**base, "type": "tableau", "page": table["page"],
                               "fragment": i, "source": rel(table_path),
                               "image": rel(preview_path) if preview_path else ""})

    ids += text_ids
    docs += text_docs
    metas += text_metas
    vectors += embedder.encode_texts(text_docs)

    # 4. Images : embedding visuel CLIP + description VLM (Qwen2.5-VL via Ollama)
    n_desc = 0
    vlm_errors: list[str] = []
    if describe_images:
        from src.multimodal.image_describer import describe_image, vlm_status
        vlm_ok, vlm_msg = vlm_status()
        if not vlm_ok:
            describe_images = False
            vlm_errors.append(vlm_msg)
            progress(f"⚠️ VLM indisponible : {vlm_msg}")

    for n, image in enumerate(manifest["images"], start=1):
        image_path = resolve_project_path(image["path"])
        if image_path is None or not image_path.is_file():
            raise FileNotFoundError(f"Image extraite introuvable : {image['path']}")
        progress(f"Image {n}/{len(manifest['images'])} : {image_path.name}")
        caption, position = image.get("caption", ""), image.get("position", "")
        description = ""
        if describe_images:
            try:
                page_txt_file = output_dir / "pages" / f"page_{image['page']:03d}.txt"
                page_ctx = page_txt_file.read_text(encoding="utf-8")[:1400] if page_txt_file.is_file() else ""
                description = describe_image(image_path, caption, position, page_context=page_ctx)
            except Exception as error:
                err_msg = f"{image_path.name} : {error}"
                vlm_errors.append(err_msg)
                progress(f"⚠️ Description VLM échouée ({err_msg})")
        if caption:   # la légende du PDF est une information fiable : on la préfixe
            part = f" ({position} part)" if position else ""
            description = f"CAPTION{part}: {caption}\n{description}".strip()

        meta = {**base, "type": "image", "page": image["page"],
                "source": rel(image_path), "image": rel(image_path),
                "caption": caption, "description": description}
        ids.append(f"{document_id}:image:{image_path.name}")
        docs.append(f"Image extraite du PDF (page {image['page']}) : {image_path.name}"
                    + (f" — {caption}" if caption else ""))
        metas.append(meta)
        vectors.append(embedder.encode_image(image_path))

        if description:
            chunks = embedder.chunk_text(description)
            for i, chunk in enumerate(chunks):
                ids.append(f"{document_id}:desc:{image_path.name}:{i}")
                docs.append(chunk)
                metas.append({**meta, "type": "description_image", "fragment": i})
            vectors += embedder.encode_texts(chunks)
            n_desc += 1

    # 5. Stockage (suppression préalable de l'ancienne version)
    progress(f"Écriture de {len(ids)} éléments dans {store.backend}…")
    store.delete_document(document_id)
    store.upsert(ids, vectors, docs, metas)

    summary = {
        "document_id": document_id,
        "pdf": pdf_path.name,
        "skipped": False,
        "loader": loader_name,
        "llamaindex_documents": manifest.get("llamaindex_documents", len(manifest["pages"])),
        "fragments_texte": sum(m["type"] == "texte" for m in metas),
        "fragments_tableau": sum(m["type"] == "tableau" for m in metas),
        "images": len(manifest["images"]),
        "images_decrites": n_desc,
        "images_sans_description": len(manifest["images"]) - n_desc,
        "vlm_errors": vlm_errors,
        "total": len(ids),
        "backend": store.backend,
        "duree_s": round(time.perf_counter() - start, 1),
    }
    progress(f"Indexation terminée : {summary}")
    return summary


def index_corpus(
    force: bool = False,
    describe_images: bool = True,
    progress: Callable[[str], None] = print,
    backend: str | None = None,
) -> dict:
    """Index only the verified PDFs listed in the active corpus manifest."""
    documents = load_active_documents()
    if not documents:
        raise ValueError(f"Aucun PDF vérifié dans le manifeste : {PDF_DIR / 'metadata' / 'documents_manifest.json'}")

    results = []
    seen_hashes: set[str] = set()
    for document in documents:
        path = corpus_pdf_path(document)
        digest = compute_document_id(path)
        if digest in seen_hashes:
            raise ValueError(f"PDF en doublon dans le manifeste : {path.name}")
        seen_hashes.add(digest)
        results.append(index_pdf(
            path,
            force=force,
            describe_images=describe_images,
            progress=progress,
            backend=backend,
            document_metadata=document,
        ))
    return {"documents": len(results), "results": results}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    backend_arg = None
    if "--backend" in sys.argv:
        idx = sys.argv.index("--backend")
        if idx + 1 < len(sys.argv):
            backend_arg = sys.argv[idx + 1]
            if backend_arg in args:
                args.remove(backend_arg)
    options = {
        "force": "--force" in sys.argv,
        "describe_images": "--no-descriptions" not in sys.argv,
        "backend": backend_arg,
    }
    if args:
        index_pdf(Path(args[0]), **options)
    else:
        index_corpus(**options)
