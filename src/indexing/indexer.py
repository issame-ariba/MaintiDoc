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
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

from src.config import DATA_DIR, DEFAULT_PDF, PROJECT_ROOT
from src.embeddings.clip_embedder import get_embedder
from src.ingestion.extract_pdf import extract_pdf
from src.vectorstore.stores import get_store

# Tableaux extraits par un script dédié, propres à un PDF donné
CURATED_TABLES = {
    DEFAULT_PDF.name: {
        "name": "Table 3 (Transformer variations)",
        "json": DATA_DIR / "tables" / "table_3.json",
        "preview": DATA_DIR / "tables" / "page_9_preview.png",
        "page": 9,
    }
}


def compute_document_id(pdf_path: str | Path) -> str:
    """Identifiant stable lié au contenu du PDF (et non à son nom)."""
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:24]


def rel(path: str | Path) -> str:
    """Chemin relatif au projet (portable d'une machine à l'autre)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def index_pdf(
    pdf_path: str | Path = DEFAULT_PDF,
    force: bool = False,
    describe_images: bool = True,
    progress: Callable[[str], None] = print,
) -> dict:
    """Extraire puis indexer un PDF. Retourne un résumé de l'indexation."""
    start = time.perf_counter()
    pdf_path = Path(pdf_path).resolve()
    store = get_store()
    document_id = compute_document_id(pdf_path)

    if store.has_document(document_id) and not force:
        progress(f"Document déjà indexé ({document_id}) — indexation sautée.")
        return {"document_id": document_id, "pdf": pdf_path.name, "skipped": True}

    # 1. Extraction
    progress("Extraction du texte, des images et des tableaux…")
    manifest = extract_pdf(pdf_path)

    progress("Chargement du modèle CLIP…")
    embedder = get_embedder()

    base = {"document_id": document_id, "pdf": pdf_path.name}
    ids, docs, metas, vectors = [], [], [], []

    # 2. Texte : fragments par page
    progress("Découpage et encodage du texte…")
    text_ids, text_docs, text_metas = [], [], []
    for page in manifest["pages"]:
        page_file = Path(manifest["output_dir"]) / "pages" / f"page_{page['page']:03d}.txt"
        for i, chunk in enumerate(embedder.chunk_text(page_file.read_text(encoding="utf-8"))):
            text_ids.append(f"{document_id}:texte:{page['page']}:{i}")
            text_docs.append(chunk)
            text_metas.append({**base, "type": "texte", "page": page["page"],
                               "fragment": i, "source": rel(page_file)})

    # 3. Tableaux : fragments du Markdown (l'en-tête est répété pour garder le contexte)
    for table in manifest["tables"]:
        markdown = Path(table["path"]).read_text(encoding="utf-8")
        header = f"Table on page {table['page']}: "
        for i, chunk in enumerate(embedder.chunk_text(markdown)):
            text_ids.append(f"{document_id}:tableau:{Path(table['path']).stem}:{i}")
            text_docs.append(header + chunk)
            text_metas.append({**base, "type": "tableau", "page": table["page"],
                               "fragment": i, "source": rel(table["path"]),
                               "image": rel(table["preview"])})

    # 3 bis. Tableau 3 extrait finement (src/ingestion/table_extractor.py) :
    #        une phrase par ligne, plus fiable que la détection générique.
    curated = CURATED_TABLES.get(pdf_path.name)
    if curated and curated["json"].is_file():
        rows = json.loads(curated["json"].read_text(encoding="utf-8"))
        for i, row in enumerate(rows):
            values = ", ".join(f"{k}={v}" for k, v in row.items()
                               if v and k not in ("group", "label", "description", "y_coordinate"))
            name = row.get("label") or f"variant ({row['group']})"
            extra = f" ({row['description']})" if row.get("description") else ""
            text_ids.append(f"{document_id}:tableau:{curated['name']}:row{i}")
            text_docs.append(f"{curated['name']}, {name}{extra}: {values}")
            text_metas.append({**base, "type": "tableau", "page": curated["page"],
                               "fragment": i, "source": rel(curated["json"]),
                               "image": rel(curated["preview"])})

    ids += text_ids
    docs += text_docs
    metas += text_metas
    vectors += embedder.encode_texts(text_docs)

    # 4. Images : embedding visuel CLIP + description VLM
    n_desc = 0
    if describe_images:
        from src.multimodal.image_describer import describe_image, vlm_available
        describe_images = vlm_available()
        if not describe_images:
            progress("VLM indisponible (Ollama) : images indexées sans description.")

    for n, image in enumerate(manifest["images"], start=1):
        image_path = Path(image["path"])
        progress(f"Image {n}/{len(manifest['images'])} : {image_path.name}")
        caption, position = image.get("caption", ""), image.get("position", "")
        description = ""
        if describe_images:
            try:
                description = describe_image(image_path, caption, position)
            except Exception as error:
                progress(f"  description impossible : {error}")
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
        "fragments_texte": sum(m["type"] == "texte" for m in metas),
        "fragments_tableau": sum(m["type"] == "tableau" for m in metas),
        "images": len(manifest["images"]),
        "images_decrites": n_desc,
        "total": len(ids),
        "backend": store.backend,
        "duree_s": round(time.perf_counter() - start, 1),
    }
    progress(f"Indexation terminée : {summary}")
    return summary


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    index_pdf(
        Path(args[0]) if args else DEFAULT_PDF,
        force="--force" in sys.argv,
        describe_images="--no-descriptions" not in sys.argv,
    )
