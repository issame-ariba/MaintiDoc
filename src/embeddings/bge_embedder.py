"""
Embedding texte BGE-M3 (Étape 1 — socle documentaire et RAG textuel).

Fournit un encodeur texte multilingue basé sur BAAI/bge-m3 (1024 dimensions)
via sentence-transformers. Ce module cohabite avec CLIP (images) existant :
il n'est PAS un remplacement, mais une option complémentaire exigée par la
feuille de route (BGE-M3 pour le texte, CLIP pour le multimodal).

Le modèle est chargé à la première utilisation (lazy) : aucun téléchargement
n'a lieu à l'import du module.
"""

from __future__ import annotations

from typing import Iterable, List

MODEL_NAME = "BAAI/bge-m3"
DEFAULT_DEVICE = "cpu"


class BGEEmbedder:
    """Encodeur de texte BGE-M3 (dense, multilingue, 1024 dimensions)."""

    def __init__(self, model_name: str = MODEL_NAME, device: str = DEFAULT_DEVICE):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        """Dimension des embeddings (1024 pour BGE-M3)."""
        self._load()
        return int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Iterable[str]) -> List[List[float]]:
        """Encoder une liste de textes en vecteurs normalisés."""
        self._load()
        text_list = list(texts)
        if not text_list:
            return []
        embeddings = self._model.encode(
            text_list, convert_to_numpy=True, normalize_embeddings=True
        )
        return embeddings.tolist()

    def encode_query(self, text: str) -> List[float]:
        """Encoder une requête en vecteur."""
        return self.encode([text])[0]
