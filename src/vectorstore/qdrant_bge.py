"""
Index Qdrant + BGE-M3 des trois manuels (feuille de route, étape 1 : « Générer les
embeddings (BGE-M3) et indexer les passages dans Qdrant »).

Rôle dans l'architecture :
    PGVector (CLIP ViT-B-32, 21 679 éléments texte/tableau/image) reste la base
    multimodale principale ; Qdrant contient des PASSAGES de page (~110 mots) encodés
    par BGE-M3 (dense, 1024 d, multilingue) et sert de troisième liste de résultats,
    fusionnée par RRF avec la recherche dense CLIP et le plein texte PostgreSQL
    (src/retrieval/hybrid.py). Les deux index partagent les mêmes métadonnées
    (document, fabricant, page physique) : les citations restent identiques.

BGE-M3 est servi par Ollama (modèle « bge-m3 », GPU) : aucun second serveur de modèles.

Usage :
    python -m src.vectorstore.qdrant_bge index     # (ré)indexe la collection, idempotent
    python -m src.vectorstore.qdrant_bge stats
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

import requests

from src.config import OLLAMA_BASE_URL, PROJECT_ROOT
from src.corpus import load_active_documents

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "maintidoc_manuals_bge_m3")
BGE_MODEL = os.getenv("BGE_MODEL", "bge-m3")
DIM = 1024
WINDOW, STRIDE = 110, 90


def embed(texts: list[str], timeout: int = 120) -> list[list[float]]:
    """Embeddings BGE-M3 normalisés via Ollama (/api/embed)."""
    r = requests.post(f"{OLLAMA_BASE_URL}/api/embed", timeout=timeout,
                      json={"model": BGE_MODEL, "input": texts, "keep_alive": "5m"})
    r.raise_for_status()
    return r.json()["embeddings"]


@lru_cache(maxsize=1)
def client():
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL, timeout=10)


def available() -> bool:
    """Qdrant joignable, collection présente et non vide, modèle BGE-M3 disponible."""
    try:
        info = client().get_collection(COLLECTION)
        if not info.points_count:
            return False
        names = {m["name"].split(":")[0] for m in
                 requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3).json()["models"]}
        return BGE_MODEL.split(":")[0] in names
    except Exception:
        return False


def page_passages() -> list[dict]:
    """Toutes les fenêtres de texte des pages (prose ET tableaux), avec provenance."""
    out = []
    for doc in load_active_documents():
        pages_dir = PROJECT_ROOT / "data" / "processed" / Path(doc["filename"]).stem / "pages"
        for f in sorted(pages_dir.glob("page_*.txt")):
            page = int(f.stem.split("_")[1])
            words = f.read_text(encoding="utf-8", errors="ignore").split()
            for i in range(0, max(1, len(words) - 30), STRIDE):
                chunk = words[i:i + WINDOW]
                if len(chunk) < 25:
                    continue
                out.append({"doc": doc, "page": page, "window": i, "text": " ".join(chunk)})
    return out


def passage_metadata(p: dict) -> dict:
    d = p["doc"]
    return {"corpus_document_id": d["document_id"], "pdf": d["filename"], "title": d.get("title"),
            "manufacturer": d["manufacturer"], "version": d.get("version"),
            "equipment_family": d.get("equipment_family"), "page": p["page"], "window": p["window"], "type": "texte"}


def _point_id(doc_id: str, page: int, window: int) -> str:
    return str(uuid.UUID(hashlib.md5(f"{doc_id}:{page}:{window}".encode()).hexdigest()))


def index(batch: int = 32, progress=print, items: list[dict] | None = None) -> dict:
    from qdrant_client.models import Distance, PointStruct, VectorParams

    qc = client()
    if not qc.collection_exists(COLLECTION):
        qc.create_collection(COLLECTION, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
    items = page_passages() if items is None else items
    progress(f"{len(items)} passages à indexer dans Qdrant ({COLLECTION}) avec {BGE_MODEL}")
    t0 = time.perf_counter()
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        vecs = embed([c["text"] for c in chunk])
        qc.upsert(COLLECTION, points=[PointStruct(
            id=_point_id(c["doc"]["document_id"], c["page"], c["window"]), vector=v,
            payload={**passage_metadata(c), "text": c["text"], "embedding_model": BGE_MODEL})
            for c, v in zip(chunk, vecs)])
        if (start // batch) % 20 == 0:
            progress(f"  {start + len(chunk)}/{len(items)} — {time.perf_counter() - t0:.0f} s")
    return stats()


def reindex_pages(doc: dict, pages: list[int]) -> dict:
    """Remplacer les passages de quelques pages (texte de page corrigé), sans toucher au reste."""
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchAny, MatchValue

    client().delete(COLLECTION, wait=True, points_selector=FilterSelector(filter=Filter(must=[
        FieldCondition(key="corpus_document_id", match=MatchValue(value=doc["document_id"])),
        FieldCondition(key="page", match=MatchAny(any=pages))])))
    items = [p for p in page_passages() if p["doc"]["document_id"] == doc["document_id"] and p["page"] in pages]
    return index(items=items, progress=lambda *_: None)


def stats() -> dict:
    info = client().get_collection(COLLECTION)
    return {"backend": "Qdrant", "url": QDRANT_URL, "collection": COLLECTION, "points": info.points_count,
            "embedding_model": BGE_MODEL, "dimension": DIM}


def health() -> dict:
    """État réel pour /health et la page Système : points indexés, modèle BGE-M3, mode de fusion."""
    mode = os.getenv("HYBRID_QDRANT", "auto")
    try:
        st = stats()
    except Exception as exc:
        return {"status": f"indisponible: {exc.__class__.__name__}", "url": QDRANT_URL, "mode": mode}
    active = mode == "on" or (mode == "auto" and available())
    return {**st, "status": "ok" if st["points"] else "vide", "mode": mode, "used_in_hybrid_search": active}


def search(query: str, corpus_ids: list[str], k: int = 40) -> list[dict]:
    """Recherche dense BGE-M3 -> lignes au format de hybrid (id, document, metadata)."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny

    vec = embed([query], timeout=int(os.getenv("QDRANT_EMBED_TIMEOUT", "30")))[0]
    flt = Filter(must=[FieldCondition(key="corpus_document_id", match=MatchAny(any=corpus_ids))]) if corpus_ids else None
    hits = client().query_points(COLLECTION, query=vec, limit=k, query_filter=flt, with_payload=True).points
    return [{"id": f"qdrant:{h.id}", "document": h.payload["text"], "similarity": h.score,
             "metadata": {k2: v for k2, v in h.payload.items() if k2 != "text"}} for h in hits]


if __name__ == "__main__":
    print(stats() if "stats" in sys.argv else index())
