"""
Étape 1 — Extraction du contenu multimodal d'un PDF (texte, images, tableaux).

Pour un PDF donné, produit dans data/processed/<nom_pdf>/ :
    pages/page_001.txt ...        texte de chaque page
    texte_complet.txt             texte global (repères de pages)
    images/page_003_image_94.png  images intégrées au PDF
    tables/page_009_table_1.md    tableaux détectés (Markdown)
    tables/page_009_table_1.png   capture de la zone du tableau
    manifest.json                 inventaire + métadonnées

Usage :
    python -m src.ingestion.extract_pdf [chemin.pdf]
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pymupdf

from src.config import DEFAULT_PDF, PROCESSED_DIR
from src.ingestion.pdf_loader import load_pdf_documents
from src.utils.paths import project_path_for_metadata, resolve_project_path

# Images trop petites (puces, logos, filets) : sans intérêt pour le RAG
MIN_IMAGE_SIDE = 64


def output_dir_for(pdf_path: Path) -> Path:
    """Dossier de sortie propre à un PDF (nom de fichier normalisé)."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(pdf_path).stem).strip("_")
    return PROCESSED_DIR / (slug or "document")


def _clean_table_markdown(markdown: str) -> str:
    """Supprimer le balisage italique ajouté par PyMuPDF dans les cellules."""
    markdown = markdown.replace("<br>", " ").replace("_", "").replace("**", "")
    return re.sub(r"[ \t]+", " ", markdown).strip()


def find_caption(page: pymupdf.Page, rect: pymupdf.Rect, max_gap: float = 120) -> str:
    """Retrouver la légende (« Figure N: … ») située sous une image."""
    best, best_gap = "", max_gap
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        text = " ".join(text.split())
        if not re.match(r"^(Figure|Fig\.|Table)\s*\d+", text):
            continue
        gap = y0 - rect.y1
        overlaps = x0 < rect.x1 + 50 and x1 > rect.x0 - 50
        if -5 <= gap < best_gap and overlaps:
            best, best_gap = text, gap
    return best


def _position(rect: pymupdf.Rect, others: list[pymupdf.Rect]) -> str:
    """Position relative d'une image quand plusieurs partagent une légende."""
    side = [o for o in others if abs(o.y0 - rect.y0) < 150 and o != rect]
    if not side:
        return ""
    return "left" if all(rect.x0 < o.x0 for o in side) else (
        "right" if all(rect.x0 > o.x0 for o in side) else "middle")


def extract_pdf(pdf_path: str | Path, output_dir: str | Path | None = None,
                use_ocr: bool = True) -> dict:
    """Extraire texte, images et tableaux d'un PDF et sauvegarder le résultat."""
    pdf_path = resolve_project_path(pdf_path)
    if pdf_path is None:
        raise FileNotFoundError(f"Chemin de PDF introuvable ou non résolvable : {pdf_path}")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Le fichier doit être un PDF.")

    out = resolve_project_path(output_dir) if output_dir else output_dir_for(pdf_path)
    if out is None:
        raise ValueError(f"Dossier de sortie non résolvable : {output_dir}")
    pages_dir, images_dir, tables_dir = out / "pages", out / "images", out / "tables"
    for folder in (pages_dir, images_dir, tables_dir):
        folder.mkdir(parents=True, exist_ok=True)
        # Repartir d'un dossier propre pour éviter les fichiers obsolètes
        for old in folder.iterdir():
            if old.is_file():
                old.unlink()

    pages, images, tables, full_text = [], [], [], []
    llama_docs = load_pdf_documents(pdf_path)
    llama_by_page: dict[int, str] = {}
    # Clé = numéro de page PHYSIQUE (1..N), jamais le « page_label » imprimé :
    # dans le manuel SKF, la page physique 78 porte l'étiquette « 74 ». Utiliser
    # l'étiquette décalait le texte de 4 pages par rapport aux tableaux/images.
    for idx, ldoc in enumerate(llama_docs, start=1):
        llama_by_page[idx] = (ldoc.text or "").strip()

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            # ---- Texte extrait via LlamaIndex PDFReader (repli PyMuPDF si vide) ----
            text = llama_by_page.get(page_number) or page.get_text("text", sort=True)
            loader = "llama_index.PDFReader" if llama_by_page.get(page_number) else "pymupdf"
            ocr_applied = False
            if use_ocr and len(text.strip()) < 20:
                # Page probablement scannée : OCR local sur le rendu de la page
                try:
                    import tempfile
                    from src.ingestion.ocr import ocr_image_file

                    pix = page.get_pixmap(dpi=200)
                    # Le descripteur est fermé avant l'écriture : sous Windows, un fichier
                    # ouvert par NamedTemporaryFile ne peut pas être rouvert par pix.save().
                    fd, tmp_path = tempfile.mkstemp(suffix=".png")
                    os.close(fd)
                    try:
                        pix.save(tmp_path)
                        ocr_text = ocr_image_file(tmp_path)
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)
                    if ocr_text.strip():
                        text = ocr_text
                        loader = "ocr_local"
                        ocr_applied = True
                except Exception as error:
                    print(f"OCR impossible page {page_number} : {error}")
            (pages_dir / f"page_{page_number:03d}.txt").write_text(text, encoding="utf-8")
            full_text.append(f"===== PAGE {page_number} =====\n\n{text}")
            pages.append({
                "page": page_number,
                "characters": len(text.strip()),
                "loader": loader,
                "ocr": ocr_applied,
            })

            # ---- Images intégrées ----
            seen = set()
            page_rects = [r for info in page.get_images(full=True)
                          for r in page.get_image_rects(info[0])[:1]]
            for image_info in page.get_images(full=True):
                xref = image_info[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    data = document.extract_image(xref)
                except Exception as error:  # image corrompue ou non supportée
                    print(f"Image ignorée (page {page_number}, xref {xref}) : {error}")
                    continue
                if not data or min(data["width"], data["height"]) < MIN_IMAGE_SIDE:
                    continue

                filename = f"page_{page_number:03d}_image_{xref}.{data['ext']}"
                (images_dir / filename).write_bytes(data["image"])
                rects = page.get_image_rects(xref)
                caption = find_caption(page, rects[0]) if rects else ""
                position = _position(rects[0], page_rects) if rects else ""
                images.append({
                    "caption": caption,
                    "position": position,
                    "filename": filename,
                    "path": project_path_for_metadata(images_dir / filename),
                    "page": page_number,
                    "xref": xref,
                    "width": data["width"],
                    "height": data["height"],
                })

            # ---- Tableaux (détection générique PyMuPDF) ----
            try:
                found = page.find_tables().tables
            except Exception as error:
                print(f"Détection de tableaux impossible page {page_number} : {error}")
                found = []

            for index, table in enumerate(found, start=1):
                markdown = _clean_table_markdown(table.to_markdown())
                if len(markdown) < 40:   # faux positifs
                    continue
                stem = f"page_{page_number:03d}_table_{index}"
                (tables_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")

                # Capture de la zone du tableau (aperçu visuel)
                rect = pymupdf.Rect(table.bbox) + (-6, -20, 6, 6)
                pix = page.get_pixmap(clip=rect & page.rect, dpi=150)
                pix.save(tables_dir / f"{stem}.png")

                tables.append({
                    "filename": f"{stem}.md",
                    "path": project_path_for_metadata(tables_dir / f"{stem}.md"),
                    "preview": project_path_for_metadata(tables_dir / f"{stem}.png"),
                    "page": page_number,
                    "rows": table.row_count,
                    "cols": table.col_count,
                })

    (out / "texte_complet.txt").write_text("\n\n".join(full_text), encoding="utf-8")

    manifest = {
        "pdf": pdf_path.name,
        "pdf_path": project_path_for_metadata(pdf_path),
        "output_dir": project_path_for_metadata(out),
        "loader": "llama_index.readers.file.PDFReader",
        "llamaindex_documents": len(llama_docs),
        "pages": pages,
        "images": images,
        "tables": tables,
        "empty_pages": [p["page"] for p in pages if p["characters"] == 0],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    result = extract_pdf(pdf)
    print(f"PDF          : {result['pdf']}")
    print(f"Pages        : {len(result['pages'])}")
    print(f"Images       : {len(result['images'])}")
    print(f"Tableaux     : {len(result['tables'])}")
    print(f"Sortie       : {result['output_dir']}")
    if result["empty_pages"]:
        print("Pages sans texte (OCR à prévoir) :", result["empty_pages"])
