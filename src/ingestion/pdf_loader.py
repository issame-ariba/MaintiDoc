"""Chargement des documents PDF via LlamaIndex (PDFReader)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from llama_index.core.schema import Document
from llama_index.readers.file import PDFReader


def load_pdf_documents(pdf_path: str | Path) -> list[Document]:
    """Charger un PDF en liste de Documents LlamaIndex (un par page)."""
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Le fichier doit être un PDF.")

    reader = PDFReader()
    documents = reader.load_data(file=pdf_path)
    for idx, doc in enumerate(documents, start=1):
        doc.metadata.setdefault("page_label", str(idx))
        doc.metadata.setdefault("file_name", pdf_path.name)
        doc.metadata["loader"] = "llama_index.readers.file.PDFReader"
        doc.metadata["source_path"] = str(pdf_path)
    return documents


def extract_pdf(
    pdf_path: str | Path,
    output_dir: str | Path = "data/extracted_text",
) -> dict:
    """Charger un PDF avec LlamaIndex et sauvegarder le texte page par page."""
    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_pdf_documents(pdf_path)
    by_page: dict[int, str] = {}
    for idx, doc in enumerate(documents, start=1):
        try:
            page_num = int(doc.metadata.get("page_label", idx))
        except (TypeError, ValueError):
            page_num = idx
        by_page[page_num] = doc.text.strip()

    pages = []
    full_text = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = by_page.get(page_number) or page.get_text("text").strip()

            pages.append({
                "page": page_number,
                "characters": len(text),
            })

            full_text.append(f"--- Page {page_number} ---\n{text}")
            page_file = output_dir / f"page_{page_number:03d}.txt"
            page_file.write_text(text, encoding="utf-8")

    complete_text = "\n\n".join(full_text)
    full_text_file = output_dir / f"{pdf_path.stem}_full_text.txt"
    full_text_file.write_text(complete_text, encoding="utf-8")

    return {
        "filename": pdf_path.name,
        "pages": len(pages),
        "llamaindex_documents": len(documents),
        "total_characters": len(complete_text),
        "output_file": str(full_text_file),
        "page_details": pages,
    }
