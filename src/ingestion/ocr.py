"""
OCR local pour les PDF scannés (Étape 1 — extraction PyMuPDF et OCR local).

Stratégie, dans l'ordre :
1. Tesseract via pytesseract si le binaire est installé (OCR classique) ;
2. Repli : transcription par le VLM local (Qwen2.5-VL via Ollama), déjà
   utilisé pour décrire les images du corpus.

Aucun service externe n'est requis. Si ni Tesseract ni le VLM ne sont
disponibles, une RuntimeError explicite est levée (jamais de texte inventé).
"""

from __future__ import annotations

from pathlib import Path

OCR_PROMPT = (
    "Transcris fidèlement tout le texte visible sur cette page (OCR). "
    "Ne décris pas la mise en page, ne résume pas, ne traduis pas : "
    "retourne uniquement le texte transcrit, ligne par ligne. "
    "Si la page ne contient aucun texte, réponds exactement : AUCUN_TEXTE"
)


def _ocr_tesseract(image_path: Path) -> str | None:
    """OCR Tesseract si disponible, sinon None."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        return pytesseract.image_to_string(Image.open(image_path), lang="fra+eng").strip()
    except Exception:
        return None


def _ocr_vlm(image_path: Path) -> str | None:
    """OCR par le VLM local Qwen2.5-VL (Ollama)."""
    from src.multimodal.image_describer import analyse_query_image, vlm_status

    ok, msg = vlm_status()
    if not ok:
        raise RuntimeError(f"OCR VLM indisponible : {msg}")
    text = analyse_query_image(image_path, OCR_PROMPT).strip()
    return None if text.upper().startswith("AUCUN_TEXTE") else text


_RAPID = None


def _ocr_rapidocr(image_path: Path) -> str | None:
    """OCR local RapidOCR (ONNX Runtime, modèles embarqués dans le paquet, hors ligne)."""
    global _RAPID
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    if _RAPID is None:
        _RAPID = RapidOCR()
    result, _ = _RAPID(str(image_path))
    if not result:
        return None
    # result : [[box, texte, score], ...] ; tri par ligne (y) puis colonne (x)
    lines = sorted(result, key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))
    return "\n".join(r[1] for r in lines if float(r[2]) >= 0.5).strip() or None


def ocr_engine_name() -> str:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return "rapidocr-onnxruntime"
    except ImportError:
        return "tesseract/vlm"


def ocr_image_file(image_path: str | Path) -> str:
    """Transcrire le texte d'une image de page (RapidOCR, Tesseract, sinon VLM local)."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable pour OCR : {image_path}")
    text = _ocr_rapidocr(image_path)
    if text:
        return text
    text = _ocr_tesseract(image_path)
    if text:
        return text
    vlm_text = _ocr_vlm(image_path)
    return vlm_text or ""
