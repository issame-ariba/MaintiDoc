"""
Magasin vectoriel Qdrant — index final de MaintiDoc (Étapes 1 et 2, L1.3).

Deux collections :
    maintidoc_text_bge_m3   passages texte / tableaux / descriptions de figures,
                            vecteurs BGE-M3 denses (1024 d, cosinus)
    maintidoc_images_clip   figures et schémas, vecteurs image CLIP ViT-B-32
                            (512 d) interrogeables en texte multilingue

Chaque point porte les métadonnées du passage (document, page, version,
niveau d'accès, rôles autorisés…). Le contrôle d'accès est appliqué DANS la
requête Qdrant (filtre ``allowed_roles``) : un passage non autorisé n'est
jamais renvoyé, même au LLM.

Connexion : QDRANT_URL (serveur, ex. Docker http://qdrant:6333) sinon mode
local embarqué (fichiers sous data/qdrant), sans serveur.

Remarque : l'ancienne version de ce module (jamais exécutée) masquait la
méthode ``_client`` par un attribut du même nom ; corrigé ici.
"""

from __future__ import annotations

import os
import threading
import uuid
from functools import lru_cache
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src.config import DATA_DIR

TEXT_COLLECTION = os.getenv("QDRANT_TEXT_COLLECTION", "maintidoc_text_bge_m3")
IMAGE_COLLECTION = os.getenv("QDRANT_IMAGE_COLLECTION", "maintidoc_images_clip")
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_PATH = os.getenv("QDRANT_PATH", str(DATA_DIR / "qdrant"))

_lock = threading.Lock()


def point_id(key: str) -> str:
    """Identifiant déterministe (ré-indexer = remplacer, jamais dupliquer)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"maintidoc:{key}"))


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, timeout=30)
    os.makedirs(QDRANT_PATH, exist_ok=True)
    return QdrantClient(path=QDRANT_PATH)


def backend_description() -> str:
    return f"Qdrant serveur ({QDRANT_URL})" if QDRANT_URL else f"Qdrant local ({QDRANT_PATH})"


def ensure_collection(name: str, size: int) -> None:
    client = get_client()
    with _lock:
        if not client.collection_exists(name):
            client.create_collection(name, vectors_config=qm.VectorParams(size=size, distance=qm.Distance.COSINE))
            for field, schema in (("doc_id", qm.PayloadSchemaType.KEYWORD),
                                  ("corpus_document_id", qm.PayloadSchemaType.KEYWORD),
                                  ("allowed_roles", qm.PayloadSchemaType.KEYWORD),
                                  ("equipment_id", qm.PayloadSchemaType.KEYWORD),
                                  ("family", qm.PayloadSchemaType.KEYWORD),
                                  ("type", qm.PayloadSchemaType.KEYWORD)):
                try:
                    client.create_payload_index(name, field, schema)
                except Exception:      # mode local : index de payload non requis
                    pass


def upsert(name: str, keys: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
    client = get_client()
    for start in range(0, len(keys), 128):
        client.upsert(name, points=[
            qm.PointStruct(id=point_id(k), vector=list(map(float, v)), payload={**p, "key": k})
            for k, v, p in zip(keys[start:start + 128], vectors[start:start + 128], payloads[start:start + 128])
        ])


def delete_document(name: str, doc_id: str) -> None:
    client = get_client()
    if client.collection_exists(name):
        client.delete(name, points_selector=qm.FilterSelector(filter=qm.Filter(
            must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])))


def build_filter(role: str | None, equipment_id: str | None = None, family: str | None = None,
                 types: Iterable[str] | None = None,
                 corpus_document_ids: Iterable[str] | None = None) -> qm.Filter:
    """Filtre d'accès obligatoire : sans rôle, aucun résultat (refus par défaut)."""
    must = [qm.FieldCondition(key="allowed_roles", match=qm.MatchAny(any=[role or "__aucun__"]))]
    if equipment_id:
        must.append(qm.FieldCondition(key="equipment_id", match=qm.MatchValue(value=equipment_id)))
    if family:
        must.append(qm.FieldCondition(key="family", match=qm.MatchValue(value=family)))
    if types:
        must.append(qm.FieldCondition(key="type", match=qm.MatchAny(any=list(types))))
    if corpus_document_ids is not None:
        ids = list(corpus_document_ids)
        if not ids:
            ids = ["__no_active_corpus_document__"]
        must.append(qm.FieldCondition(
            key="corpus_document_id",
            match=qm.MatchAny(any=ids),
        ))
    return qm.Filter(must=must)


def search(name: str, vector: list[float], k: int, query_filter: qm.Filter) -> list[dict]:
    client = get_client()
    if not client.collection_exists(name):
        return []
    res = client.query_points(name, query=list(map(float, vector)), limit=k,
                              query_filter=query_filter, with_payload=True)
    return [{"score": float(p.score), **(p.payload or {})} for p in res.points]


def retrieve(name: str, keys: list[str]) -> dict[str, dict]:
    if not keys:
        return {}
    client = get_client()
    pts = client.retrieve(name, ids=[point_id(k) for k in keys], with_payload=True)
    return {p.payload["key"]: p.payload for p in pts}


def count(name: str) -> int:
    client = get_client()
    return client.count(name).count if client.collection_exists(name) else 0


def stats() -> dict:
    return {"backend": backend_description(),
            TEXT_COLLECTION: count(TEXT_COLLECTION), IMAGE_COLLECTION: count(IMAGE_COLLECTION)}


class QdrantStore:
    """Compatibilité avec l'ancienne interface (collection unique)."""

    def __init__(self, collection_name: str = TEXT_COLLECTION, **_):
        self.collection_name = collection_name

    def search(self, query_vector, top_k: int = 5, role: str = "responsable"):
        return search(self.collection_name, list(query_vector), top_k, build_filter(role))

    def collection_info(self) -> dict:
        return {"name": self.collection_name, "points_count": count(self.collection_name)}
