from pathlib import Path

import pymupdf
from llama_index.readers.file import PDFReader


def extract_pdf(
    pdf_path: str | Path,
    output_dir: str | Path = "data/extracted_text",
) -> dict:
    """
    Charge un PDF avec LlamaIndex et extrait son texte
    page par page avec PyMuPDF.
    """

    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Le fichier doit être un PDF.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chargement du PDF avec LlamaIndex
    reader = PDFReader()
    documents = reader.load_data(file=pdf_path)

    # 2. Extraction du texte page par page avec PyMuPDF
    pages = []
    full_text = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            pages.append({
                "page": page_number,
                "characters": len(text),
            })

            full_text.append(
                f"--- Page {page_number} ---\n{text}"
            )

            # Sauvegarde individuelle de chaque page
            page_file = output_dir / f"page_{page_number:03d}.txt"
            page_file.write_text(text, encoding="utf-8")

    # 3. Sauvegarde du texte complet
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