"""
Indexation du corpus dans Qdrant (Étapes 1 et 2 — L1.3).

    chunks.jsonl  --BGE-M3-->      collection maintidoc_text_bge_m3
    figures.json  --CLIP image-->  collection maintidoc_images_clip

Idempotent : identifiants de points déterministes (uuid5 du chunk_id) et
suppression préalable des points du document ré-indexé ; aucune autre
collection (PGVector, ChromaDB) n'est touchée.

Usage : python -m src.indexing.qdrant_indexer
"""

from __future__ import annotations

import time
from functools import lru_cache

from src.ingestion.corpus_ingest import load_chunks, load_figures
from src.vectorstore import qdrant_store as qs
from src.utils.paths import resolve_project_path

PAYLOAD_KEYS = ("chunk_id", "doc_id", "corpus_document_id", "title", "manufacturer", "family",
                "equipment_family", "equipment_type", "model", "document_type", "language",
                "source_url", "download_date", "page_count", "size_bytes", "sha256",
                "verification_status", "equipment_id", "doc_type", "version", "access_level",
                "allowed_roles", "source", "pdf", "page", "type", "ocr",
                "image", "figure_id", "synthetic", "text")


@lru_cache(maxsize=1)
def get_bge():
    from src.embeddings.bge_embedder import BGEEmbedder

    return BGEEmbedder()


def index_all(progress=print) -> dict:
    t0 = time.perf_counter()
    chunks = load_chunks()
    figures = load_figures()
    bge = get_bge()

    progress(f"Encodage BGE-M3 de {len(chunks)} passages…")
    vectors = []
    texts = [c["text"] for c in chunks]
    for start in range(0, len(texts), 16):
        vectors += bge.encode(texts[start:start + 16])
        progress(f"  {min(start + 16, len(texts))}/{len(texts)}")
    qs.ensure_collection(qs.TEXT_COLLECTION, len(vectors[0]))
    for doc_id in sorted({c["doc_id"] for c in chunks}):
        qs.delete_document(qs.TEXT_COLLECTION, doc_id)
    qs.upsert(qs.TEXT_COLLECTION, [c["chunk_id"] for c in chunks], vectors,
              [{k: c.get(k) for k in PAYLOAD_KEYS} for c in chunks])

    progress(f"Encodage CLIP de {len(figures)} figures…")
    from src.embeddings import mclip

    image_paths = []
    missing = []
    for figure in figures:
        image_path = resolve_project_path(figure["path"])
        if image_path is None or not image_path.is_file():
            missing.append(figure["path"])
        else:
            image_paths.append(image_path)
    if missing:
        raise FileNotFoundError(f"Images de figures introuvables : {missing}")
    img_vecs = mclip.encode_images(image_paths) if image_paths else []
    qs.ensure_collection(qs.IMAGE_COLLECTION, mclip.DIMENSION)
    for doc_id in sorted({f["doc_id"] for f in figures}):
        qs.delete_document(qs.IMAGE_COLLECTION, doc_id)
    qs.upsert(qs.IMAGE_COLLECTION, [f["figure_id"] for f in figures], img_vecs,
              [{**{k: f.get(k) for k in ("figure_id", "doc_id", "corpus_document_id", "title",
                                          "manufacturer", "family", "equipment_family", "equipment_type",
                                          "model", "document_type", "language", "source_url",
                                          "download_date", "page_count", "size_bytes", "sha256",
                                          "verification_status",
                                          "equipment_id", "version", "access_level", "allowed_roles", "source", "pdf",
                                          "page", "caption", "description", "description_origin")},
                "type": "image", "image": f["path"]} for f in figures])
    summary = {**qs.stats(), "duree_s": round(time.perf_counter() - t0, 1)}
    progress(f"Indexation Qdrant terminée : {summary}")
    return summary


if __name__ == "__main__":
    index_all()
