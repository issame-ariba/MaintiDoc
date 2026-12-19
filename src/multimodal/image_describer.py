"""
Description textuelle des images avec un VLM local (Qwen2.5-VL via Ollama).

Les descriptions sont indexées en plus des embeddings CLIP de l'image : elles
rendent les figures interrogeables par le texte (la similarité texte-image de
CLIP est faible sur les schémas techniques). Un cache évite de régénérer une
description déjà calculée (clé = SHA-256 du fichier image).
"""

from __future__ import annotations

import base64
import os
import hashlib
import json
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from src.config import OLLAMA_BASE_URL, PROCESSED_DIR, VLM_MODEL
from src.utils.paths import resolve_project_path

CACHE_FILE = PROCESSED_DIR / "image_descriptions.json"

DESCRIPTION_PROMPT = """
You analyse a figure extracted from a technical or scientific PDF.
Describe ONLY what is really visible in the image and supported by the PDF context below.

Answer in English with this exact structure:
TYPE: nature of the figure (diagram, chart, photo, table...).
VISIBLE TEXT: exact titles, labels, inputs, outputs and symbols readable on the diagram.
COMPONENTS & FLOW: trace every block and arrow strictly in dataflow order from inputs (usually bottom/left) to outputs (usually top/right). Do NOT reverse arrow directions. Mention residual/skip connections (e.g. Add & Norm) and all inputs/outputs explicitly.
SUMMARY: one self-contained technical paragraph of 60 to 100 words accurate enough for technical retrieval.

Strict rules:
- Follow arrow directions strictly (e.g. if Linear points into Softmax into Output Probabilities, state Linear -> Softmax -> Output Probabilities; never reverse them).
- Keep the exact Figure number from the caption (do NOT rename Figure 2 to Figure 3).
- Do NOT invent formulas, equations, dimensions or components that are not visible or in the PDF context.
- Say "unreadable" if any text cannot be read. List each label clearly without duplicating blocks.
""".strip()

CONTEXT_PROMPT = """

Context from the PDF (use it strictly to keep accurate terminology and figure numbers):
- Caption printed under the figure: "{caption}"
{position_line}{page_context_line}"""

QUESTION_PROMPT = """
You analyse an image provided by a user of a document assistant.
Describe only what is really visible (type of image, readable text,
components and their connections), then answer the question below if the image
allows it. Do not invent anything.

Question: {question}
""".strip()


def image_to_base64(image_path: str | Path, max_side: int = 1280) -> str:
    """Encoder une image en base64 (réduite pour limiter le coût du VLM)."""
    image_path = resolve_project_path(image_path)
    if image_path is None or not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable pour le VLM : {image_path}")
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buffer = BytesIO()
        img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ask_vlm(image_path: str | Path, prompt: str, max_tokens: int = 500,
            timeout: int = 600) -> str:
    """Envoyer une image + une consigne au VLM servi par Ollama."""
    image_path = resolve_project_path(image_path)
    if image_path is None or not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable pour le VLM : {image_path}")
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": VLM_MODEL,
                "prompt": prompt,
                "images": [image_to_base64(image_path)],
                "stream": False,
                # Libère vite la VRAM (8 Go partagés avec Qwen3:14b)
                "keep_alive": os.getenv("VLM_KEEP_ALIVE", "1m"),
                "options": {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": 8192,
                            "repeat_penalty": 1.3, "repeat_last_n": 128},
            },
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Serveur Ollama inaccessible sur {OLLAMA_BASE_URL}. "
            "Démarrez Ollama avec `ollama serve`."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Délai dépassé lors de l'appel VLM ({VLM_MODEL}) sur {image_path.name}."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = response.text[:300] if response is not None else str(exc)
        raise RuntimeError(
            f"Erreur HTTP Ollama pour le modèle VLM '{VLM_MODEL}' : {detail}"
        ) from exc

    text = response.json().get("response", "").strip()
    if not text:
        raise RuntimeError(
            f"Le VLM '{VLM_MODEL}' a renvoyé une description vide pour {image_path.name}."
        )
    return text


def _load_cache() -> dict:
    if CACHE_FILE.is_file():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def cache_key(image_path: str | Path) -> str:
    image_path = resolve_project_path(image_path)
    if image_path is None or not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable pour le cache VLM : {image_path}")
    return f"{VLM_MODEL}:{hashlib.sha256(image_path.read_bytes()).hexdigest()}"


def describe_image(image_path: str | Path, caption: str = "", position: str = "",
                   use_cache: bool = True, page_context: str = "") -> str:
    """Retourner la description d'une image extraite (avec cache).

    caption / position : légende trouvée sous l'image dans le PDF et position
    de l'image (left/right) quand plusieurs sous-figures partagent la légende.
    """
    image_path = resolve_project_path(image_path)
    if image_path is None or not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable pour le VLM : {image_path}")
    key = cache_key(image_path)
    cache = _load_cache() if use_cache else {}
    if key in cache:
        return cache[key]

    prompt = DESCRIPTION_PROMPT
    if caption or page_context:
        position_line = (f"- This image is the {position} part of that figure.\n"
                         if position else "")
        page_context_line = (f"- Excerpt from the same PDF page:\n{page_context[:1400]}\n"
                             if page_context else "")
        prompt += CONTEXT_PROMPT.format(
            caption=caption or "(none)",
            position_line=position_line,
            page_context_line=page_context_line,
        )
    description = ask_vlm(image_path, prompt)
    if use_cache and description:
        cache = _load_cache()
        cache[key] = description
        _save_cache(cache)
    return description


def analyse_query_image(image_path: str | Path, question: str) -> str:
    """Analyser une image fournie par l'utilisateur (sans cache)."""
    return ask_vlm(image_path, QUESTION_PROMPT.format(question=question or "What is it?"))


def vlm_status() -> tuple[bool, str]:
    """Vérifier Ollama et le modèle VLM en retournant (disponible, message)."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        return False, (
            f"Ollama est injoignable sur {OLLAMA_BASE_URL}. "
            "Lancez `ollama serve` avant d'indexer les images."
        )
    except Exception as exc:
        return False, f"Erreur lors de la vérification d'Ollama ({OLLAMA_BASE_URL}) : {exc}"

    models = [m.get("name", "") for m in resp.json().get("models", [])]
    if VLM_MODEL in models or f"{VLM_MODEL}:latest" in models:
        return True, f"VLM '{VLM_MODEL}' disponible sur Ollama."
    return False, (
        f"Modèle VLM '{VLM_MODEL}' absent d'Ollama (modèles détectés : {models}). "
        f"Installez-le avec `ollama pull {VLM_MODEL}`."
    )


def vlm_available() -> bool:
    """Vérifier que le serveur Ollama répond et que le VLM est installé."""
    ok, _ = vlm_status()
    return ok
