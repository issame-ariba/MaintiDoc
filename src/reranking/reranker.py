"""
Reranker multilingue (Étape 2 — L2.4 « reranker adapté et versionné »).

    initial : cross-encoder/ms-marco-MiniLM-L-12-v2 (33 M paramètres, entraîné sur MS MARCO).
              Le corpus est en anglais et le reranker reçoit la requête traduite en anglais
              (glossaire + réécriture Qwen3). Le modèle multilingue
              cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 est utilisable via RERANKER_BASE_MODEL

    multi   : cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingue, 470 Mo) : lit la question
              française et le passage anglais sans traduction. Réglage par défaut (RAG_RERANK=multi) :
              gain mesuré dans reports/RETRIEVAL_V2.md. Sans le modèle, l'ordre de fusion est conservé.
    adapté  : même modèle affiné sur le jeu d'adaptation MaintiDoc
              (src/reranking/train.py), sauvegardé dans
              data/reranking/models/maintidoc-reranker-v<N>/ avec un manifeste
              (modèle de base, hachage du jeu de données, hyperparamètres, date).

L'ancienne implémentation (modèle anglais ms-marco, chargement du modèle
adapté défaillant) est conservée dans src/reranking/legacy/.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from src.config import PROJECT_ROOT

MULTI_MODEL_NAME = os.getenv("RERANKER_MULTI_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
BASE_MODEL_NAME = os.getenv("RERANKER_BASE_MODEL", "cross-encoder/ms-marco-MiniLM-L-12-v2")
MODEL_DIR = PROJECT_ROOT / "data" / "reranking" / "models"
MAX_LENGTH = 384


def latest_adapted_dir() -> Path | None:
    """Dernière version adaptée (ou celle imposée par RERANKER_ADAPTED_VERSION)."""
    forced = os.getenv("RERANKER_ADAPTED_VERSION")
    if forced:
        p = MODEL_DIR / f"maintidoc-reranker-{forced}"
        return p if p.is_dir() else None
    versions = sorted(MODEL_DIR.glob("maintidoc-reranker-v*"),
                      key=lambda p: int(p.name.rsplit("-v", 1)[1]) if p.name.rsplit("-v", 1)[1].isdigit() else 0)
    return versions[-1] if versions else None


def next_version_dir() -> Path:
    cur = latest_adapted_dir()
    n = int(cur.name.rsplit("-v", 1)[1]) + 1 if cur else 1
    return MODEL_DIR / f"maintidoc-reranker-v{n}"


@lru_cache(maxsize=4)
def get_reranker(kind: str = "adapted"):
    """CrossEncoder « base » ou « adapted » (repli sur base si aucun modèle adapté)."""
    from sentence_transformers import CrossEncoder

    if kind == "adapted":
        path = latest_adapted_dir()
        if path is None:
            raise FileNotFoundError("Aucun reranker adapté : lancer python -m src.reranking.train")
        return CrossEncoder(str(path), device="cpu", max_length=MAX_LENGTH)
    if kind == "multi":
        return CrossEncoder(MULTI_MODEL_NAME, device="cpu", max_length=MAX_LENGTH)
    return CrossEncoder(BASE_MODEL_NAME, device="cpu", max_length=MAX_LENGTH)


def adapted_manifest() -> dict | None:
    path = latest_adapted_dir()
    if path and (path / "maintidoc_manifest.json").is_file():
        return json.loads((path / "maintidoc_manifest.json").read_text(encoding="utf-8"))
    return None


def score(query: str, texts: list[str], kind: str = "adapted") -> list[float]:
    if not texts:
        return []
    model = get_reranker(kind)
    return [float(s) for s in model.predict([(query, t) for t in texts], show_progress_bar=False)]


def rerank(query: str, items: list[dict], kind: str = "adapted", text_key: str = "text") -> list[dict]:
    scores = score(query, [it.get(text_key) or "" for it in items], kind)
    for it, s in zip(items, scores):
        it["rerank_score"] = round(s, 4)
    return sorted(items, key=lambda it: -it["rerank_score"])
