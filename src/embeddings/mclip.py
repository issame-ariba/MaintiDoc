"""
Encodeur multilingue compatible CLIP (Étape 2 — recherche texte-image).

    images : sentence-transformers/clip-ViT-B-32  (encodeur image CLIP OpenAI)
    textes : sentence-transformers/clip-ViT-B-32-multilingual-v1
             (encodeur texte multilingue — 50+ langues dont le français —
              distillé pour être ALIGNÉ sur l'espace de clip-ViT-B-32)

Une requête en français (« voyant orange du panneau ») est donc comparable
directement aux vecteurs des figures. L'ancien encodeur open_clip
ViT-B-32/laion2b (anglais) reste utilisé par l'index historique PGVector.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from PIL import Image

from src.utils.paths import resolve_project_path

IMAGE_MODEL = os.getenv("MCLIP_IMAGE_MODEL", "sentence-transformers/clip-ViT-B-32")
TEXT_MODEL = os.getenv("MCLIP_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1")
DIMENSION = 512


@lru_cache(maxsize=1)
def _image_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(IMAGE_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _text_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(TEXT_MODEL, device="cpu")


def encode_images(paths: list[str | Path]) -> list[list[float]]:
    images = []
    for path in paths:
        resolved = resolve_project_path(path)
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(f"Image introuvable pour CLIP : {path}")
        images.append(Image.open(resolved).convert("RGB"))
    vecs = _image_model().encode(images, normalize_embeddings=True, convert_to_numpy=True)
    return vecs.tolist()


def encode_image(path: str | Path) -> list[float]:
    return encode_images([path])[0]


def encode_texts(texts: list[str]) -> list[list[float]]:
    return _text_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True).tolist()


def encode_text(text: str) -> list[float]:
    return encode_texts([text])[0]
