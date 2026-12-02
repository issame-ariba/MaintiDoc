"""
Description textuelle des images avec un VLM local (Qwen2.5-VL via Ollama).

Les descriptions sont indexées en plus des embeddings CLIP de l'image : elles
rendent les figures interrogeables par le texte (la similarité texte-image de
CLIP est faible sur les schémas techniques). Un cache évite de régénérer une
description déjà calculée (clé = SHA-256 du fichier image).
"""

from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from src.config import OLLAMA_BASE_URL, PROCESSED_DIR, VLM_MODEL

CACHE_FILE = PROCESSED_DIR / "image_descriptions.json"

DESCRIPTION_PROMPT = """
You analyse a figure extracted from a technical or scientific PDF.
Describe ONLY what is really visible.

Answer in English with this structure:
TYPE: nature of the figure (diagram, chart, photo, table...).
VISIBLE TEXT: titles, labels and symbols that are readable.
COMPONENTS: the main blocks/elements and how they are connected.
SUMMARY: one self-contained technical paragraph of 50 to 90 words
that would let someone find this figure with a text search.

Rules: do not invent components that are not visible, do not turn a guess
into a fact, say "unreadable" if a text cannot be read. List each label only
once, even if it appears several times in the figure.
""".strip()

CONTEXT_PROMPT = """

Context from the PDF (use it to name the figure correctly):
- Caption printed under the figure: "{caption}"
{position_line}"""

QUESTION_PROMPT = """
You analyse an image provided by a user of a document assistant.
Describe only what is really visible (type of image, readable text,
components and their connections), then answer the question below if the image
allows it. Do not invent anything.

Question: {question}
""".strip()


def image_to_base64(image_path: str | Path, max_side: int = 1280) -> str:
    """Encoder une image en base64 (réduite pour limiter le coût du VLM)."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buffer = BytesIO()
        img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ask_vlm(image_path: str | Path, prompt: str, max_tokens: int = 500,
            timeout: int = 600) -> str:
    """Envoyer une image + une consigne au VLM servi par Ollama."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": VLM_MODEL,
            "prompt": prompt,
            "images": [image_to_base64(image_path)],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": 8192,
                        "repeat_penalty": 1.3, "repeat_last_n": 128},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def _load_cache() -> dict:
    if CACHE_FILE.is_file():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def cache_key(image_path: str | Path) -> str:
    return f"{VLM_MODEL}:{hashlib.sha256(Path(image_path).read_bytes()).hexdigest()}"


def describe_image(image_path: str | Path, caption: str = "", position: str = "",
                   use_cache: bool = True) -> str:
    """Retourner la description d'une image extraite (avec cache).

    caption / position : légende trouvée sous l'image dans le PDF et position
    de l'image (left/right) quand plusieurs sous-figures partagent la légende.
    """
    image_path = Path(image_path)
    key = cache_key(image_path)
    cache = _load_cache() if use_cache else {}
    if key in cache:
        return cache[key]

    prompt = DESCRIPTION_PROMPT
    if caption:
        position_line = (f"- This image is the {position} part of that figure."
                         if position else "")
        prompt += CONTEXT_PROMPT.format(caption=caption, position_line=position_line)
    description = ask_vlm(image_path, prompt)
    if use_cache and description:
        cache = _load_cache()
        cache[key] = description
        _save_cache(cache)
    return description


def analyse_query_image(image_path: str | Path, question: str) -> str:
    """Analyser une image fournie par l'utilisateur (sans cache)."""
    return ask_vlm(image_path, QUESTION_PROMPT.format(question=question or "What is it?"))


def vlm_available() -> bool:
    """Vérifier que le serveur Ollama répond et que le VLM est installé."""
    try:
        tags = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5).json()
        return any(m["name"] == VLM_MODEL for m in tags.get("models", []))
    except Exception:
        return False
