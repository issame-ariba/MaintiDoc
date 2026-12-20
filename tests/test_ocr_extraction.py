"""OCR local sur une page scannée (sans couche texte) : PyMuPDF + RapidOCR, aussi sous Windows."""

import shutil
import uuid
from pathlib import Path

import pymupdf
import pytest

from src.ingestion.extract_pdf import extract_pdf

pytest.importorskip("rapidocr_onnxruntime")


def _scanned_pdf(path: Path) -> None:
    """PDF d'une page dont le texte n'existe que sous forme d'image (page « scannée »)."""
    src = pymupdf.open()
    page = src.new_page(width=595, height=842)
    page.insert_text((60, 120), "PUMP MAINTENANCE", fontsize=28)
    page.insert_text((60, 180), "Check the shaft seal every month.", fontsize=20)
    png = page.get_pixmap(dpi=150).tobytes("png")
    out = pymupdf.open()
    out.new_page(width=595, height=842).insert_image(pymupdf.Rect(0, 0, 595, 842), stream=png)
    out.save(path)


@pytest.fixture
def work_dir():
    # extract_pdf n'écrit que dans le projet : dossier ignoré par git, supprimé après le test
    d = Path(__file__).resolve().parents[1] / "data" / "uploads" / f"pytest_ocr_{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_scanned_page_is_ocred(work_dir):
    tmp_path = work_dir
    pdf = tmp_path / "scan.pdf"
    _scanned_pdf(pdf)
    assert not pymupdf.open(pdf)[0].get_text().strip()          # aucune couche texte
    result = extract_pdf(pdf, tmp_path / "out")
    page = result["pages"][0]
    assert page["ocr"] is True
    text = (tmp_path / "out" / "pages" / "page_001.txt").read_text(encoding="utf-8").upper()
    assert "PUMP" in text and "SEAL" in text
    assert not list(Path(tmp_path).glob("*.png"))                # fichier temporaire supprimé
