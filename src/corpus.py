"""Verified active PDF corpus metadata."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import PDF_DIR
from src.utils.paths import resolve_project_path

CORPUS_MANIFEST = PDF_DIR / "metadata" / "documents_manifest.json"
MAX_ACTIVE_DOCUMENTS = 3


def load_active_documents() -> list[dict]:
    if not CORPUS_MANIFEST.is_file():
        return []
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    documents = manifest.get("documents")
    if not isinstance(documents, list):
        raise ValueError(f"Le manifeste ne contient pas une liste de documents : {CORPUS_MANIFEST}")
    if len(documents) > MAX_ACTIVE_DOCUMENTS:
        raise ValueError(f"Le corpus actif dépasse {MAX_ACTIVE_DOCUMENTS} PDF.")
    for document in documents:
        if not document.get("document_id") or not document.get("filename") or not document.get("path"):
            raise ValueError("Chaque document du manifeste doit avoir document_id, filename et path.")
        if document.get("verification_status") != "verified":
            raise ValueError(f"Le document {document['filename']} n'est pas vérifié.")
    return documents


def active_corpus_document_ids() -> list[str]:
    return [document["document_id"] for document in load_active_documents()]


def corpus_pdf_path(document: dict) -> Path:
    path = resolve_project_path(document["path"])
    if path is None or not path.is_file():
        raise FileNotFoundError(f"PDF du corpus absent : {document['path']}")
    return path
