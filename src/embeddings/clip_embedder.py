"""
Étape 2 — Vectorisation dans un espace latent commun avec CLIP (open_clip).

Le texte et les images sont encodés par deux encodeurs différents, mais leurs
vecteurs (512 dimensions pour ViT-B-32) vivent dans le même espace. Après
normalisation L2, le produit scalaire de deux vecteurs = similarité cosinus.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import open_clip
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from open_clip.tokenizer import SimpleTokenizer
from PIL import Image

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLIP_DEVICE,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
)
from src.utils.paths import resolve_project_path


class ClipEmbedder:
    """Encodeur multimodal texte + image basé sur CLIP."""

    def __init__(
        self,
        model_name: str = CLIP_MODEL_NAME,
        pretrained: str = CLIP_PRETRAINED,
        device: str = CLIP_DEVICE,
    ):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.model_name = model_name
        self.pretrained = pretrained

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.bpe = SimpleTokenizer()   # pour mesurer les longueurs en tokens

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=lambda t: len(self.bpe.encode(t)),
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",      # le point reste en fin de phrase
            strip_whitespace=True,
        )

    # ------------------------------------------------------------------
    @property
    def dimension(self) -> int:
        return int(self.model.text_projection.shape[1])

    def chunk_text(self, text: str) -> list[str]:
        """Découper un texte en fragments <= CHUNK_SIZE tokens BPE (limite CLIP : 77)."""
        text = " ".join(text.split())   # normaliser espaces et retours à la ligne
        if not text:
            return []
        return [c for c in self.splitter.split_text(text) if len(c) > 3]

    @staticmethod
    def _normalize(vectors: torch.Tensor) -> torch.Tensor:
        return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Encoder une liste de textes en vecteurs normalisés."""
        vectors = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer(texts[start:start + batch_size]).to(self.device)
            encoded = self.model.encode_text(tokens).float()
            vectors.extend(self._normalize(encoded).cpu().tolist())
        return vectors

    def encode_text(self, text: str) -> list[float]:
        return self.encode_texts([text])[0]

    @torch.inference_mode()
    def encode_image(self, image: str | Path | Image.Image) -> list[float]:
        """Encoder une image (chemin ou objet PIL) en vecteur normalisé."""
        if isinstance(image, Image.Image):
            tensor = self.preprocess(image.convert("RGB"))
        else:
            image_path = resolve_project_path(image)
            if image_path is None or not image_path.is_file():
                raise FileNotFoundError(f"Image introuvable pour CLIP : {image}")
            with Image.open(image_path) as img:
                tensor = self.preprocess(img.convert("RGB"))
        encoded = self.model.encode_image(tensor.unsqueeze(0).to(self.device)).float()
        return self._normalize(encoded).cpu().tolist()[0]


@lru_cache(maxsize=1)
def get_embedder() -> ClipEmbedder:
    """Instance partagée (le chargement du modèle prend quelques secondes)."""
    return ClipEmbedder()
