"""
Reranker multilingue pour le RAG (Étape 2 — fine-tuning).

Wrappe un CrossEncoder (sentence-transformers) pour réordonner les passages
retournés par la recherche initiale. Supporte :
  - un reranker "initial" (modèle de base, non adapté) ;
  - un reranker "adapté" (fine-tuné sur le dataset MaintiDoc).

Le modèle est sérialisé sous `data/reranking/models/`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

MODEL_DIR = Path("data/reranking/models")
BASE_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-12-v2"


@dataclass
class RankedPassage:
    text: str
    score: float
    metadata: dict


class Reranker:
    """Reranker basé sur un CrossEncoder (interaction fine query ↔ passage)."""

    def __init__(self, model_name: str = BASE_MODEL_NAME, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._adapted = False

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.model_name, device=self.device)

    def rank(
        self,
        query: str,
        passages: Iterable[tuple[str, dict]],
        top_k: int | None = None,
    ) -> list[RankedPassage]:
        """Réordonner des passages (texte, métadonnées) par pertinence."""
        self._load()
        items = list(passages)
        if not items:
            return []
        texts = [t for t, _ in items]
        pairs = [[query, t] for t in texts]
        scores = self._model.predict(pairs, convert_to_numpy=True)
        ranked = sorted(
            zip(items, scores), key=lambda x: x[1], reverse=True
        )
        result = [
            RankedPassage(
                text=item[0][0],
                score=float(item[1]),
                metadata=item[0][1],
            )
            for item in ranked
        ]
        if top_k is not None:
            result = result[:top_k]
        return result

    def is_adapted(self) -> bool:
        return self._adapted

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._load()
        self._model.save(str(path))
        (path / "adapted.json").write_text(
            json.dumps({"adapted": self._adapted, "base": self.model_name}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu") -> "Reranker":
        path = Path(path)
        adapted_file = path / "adapted.json"
        adapted = False
        base = BASE_MODEL_NAME
        if adapted_file.is_file():
            meta = json.loads(adapted_file.read_text(encoding="utf-8"))
            adapted = meta.get("adapted", False)
            base = meta.get("base", BASE_MODEL_NAME)
        reranker = cls(model_name=base, device=device)
        reranker._load()
        reranker._adapted = adapted
        return reranker
