"""
Étape 3 — Base de données vectorielle.

Deux implémentations interchangeables, choisies par VECTOR_BACKEND (.env) :
    - ChromaStore   : ChromaDB persistant sur disque (par défaut)
    - PGVectorStore : PostgreSQL + extension pgvector (variables DB_*)

Les deux utilisent la distance cosinus (index HNSW) et renvoient des résultats
au même format :
    {"id", "document", "metadata", "similarity"}   avec similarity = 1 - distance
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from functools import lru_cache

from src.config import CHROMA_DIR, COLLECTION_NAME, VECTOR_BACKEND

VALID_BACKENDS = ("chroma", "pgvector")
_active_backend = VECTOR_BACKEND if VECTOR_BACKEND in VALID_BACKENDS else "chroma"
_backend_lock = threading.Lock()


def get_active_backend() -> str:
    """Retourner le backend vectoriel actif."""
    with _backend_lock:
        return _active_backend


def set_active_backend(backend: str) -> str:
    """Changer dynamiquement le backend vectoriel actif ('chroma' | 'pgvector')."""
    normalized = (backend or "").strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(f"VECTOR_BACKEND inconnu : {backend!r} (chroma | pgvector)")
    with _backend_lock:
        global _active_backend
        _active_backend = normalized
        return _active_backend


class VectorStore(ABC):
    backend: str = "?"

    @abstractmethod
    def upsert(self, ids, embeddings, documents, metadatas) -> None: ...

    @abstractmethod
    def delete_document(self, document_id: str) -> None: ...

    @abstractmethod
    def query(
        self,
        embedding,
        k: int = 5,
        types: list[str] | None = None,
        corpus_document_ids: list[str] | None = None,
    ) -> list[dict]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def has_document(self, document_id: str) -> bool: ...

    @abstractmethod
    def has_corpus_document(self, document_id: str, corpus_document_id: str) -> bool: ...

    @abstractmethod
    def list_documents(self) -> list[dict]: ...


# ----------------------------------------------------------------------------
class ChromaStore(VectorStore):
    backend = "ChromaDB"

    def __init__(self, path=CHROMA_DIR, collection_name=COLLECTION_NAME):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,            # embeddings calculés par CLIP
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids, embeddings, documents, metadatas):
        batch = 128
        for start in range(0, len(ids), batch):
            end = start + batch
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

    def delete_document(self, document_id):
        self.collection.delete(where={"document_id": document_id})

    def query(self, embedding, k=5, types=None, corpus_document_ids=None):
        total = self.collection.count()
        if total == 0 or corpus_document_ids == []:
            return []
        options = {}
        filters = []
        if types:
            filters.append({"type": types[0]} if len(types) == 1 else {"type": {"$in": types}})
        if corpus_document_ids is not None:
            filters.append({"corpus_document_id": {"$in": corpus_document_ids}})
        if filters:
            options["where"] = filters[0] if len(filters) == 1 else {"$and": filters}
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
            **options,
        )
        return [
            {"id": i, "document": d, "metadata": m, "similarity": 1 - dist}
            for i, d, m, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    def count(self):
        return self.collection.count()

    def has_document(self, document_id):
        return bool(self.collection.get(where={"document_id": document_id}, limit=1)["ids"])

    def has_corpus_document(self, document_id, corpus_document_id):
        return bool(self.collection.get(
            where={"$and": [
                {"document_id": document_id},
                {"corpus_document_id": corpus_document_id},
            ]},
            limit=1,
        )["ids"])

    def list_documents(self):
        res = self.collection.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for meta in res["metadatas"]:
            entry = docs.setdefault(
                meta["document_id"],
                {"document_id": meta["document_id"], "pdf": meta.get("pdf"), "elements": 0},
            )
            entry["elements"] += 1
        return list(docs.values())

    def export_all(self) -> tuple[list[str], list[list[float]], list[str], list[dict]]:
        res = self.collection.get(include=["embeddings", "documents", "metadatas"])
        embs = [list(map(float, e)) for e in res["embeddings"]]
        return res["ids"], embs, res["documents"], res["metadatas"]


# ----------------------------------------------------------------------------
class PGVectorStore(VectorStore):
    backend = "PGVector"

    def __init__(self, table=COLLECTION_NAME, dimension: int = 512):
        from psycopg import sql

        self.table = table
        self.dimension = dimension
        self._lock = threading.RLock()
        self._tbl = sql.Identifier(table)
        self._idx_hnsw = sql.Identifier(f"{table}_hnsw")
        self._idx_doc = sql.Identifier(f"{table}_doc")
        self.conn = None
        self._connect()
        self._init_schema()

    def _connect(self):
        from pgvector.psycopg import register_vector

        from src.database.connection import get_connection

        if self.conn is not None and not self.conn.closed:
            return
        self.conn = get_connection()
        self.conn.autocommit = True
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

    def _init_schema(self):
        from psycopg import sql

        with self._lock:
            self._connect()
            self.conn.execute(
                sql.SQL("""
                    CREATE TABLE IF NOT EXISTS {table} (
                        id          TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        type        TEXT NOT NULL,
                        page        INTEGER,
                        contenu     TEXT,
                        metadata    JSONB,
                        embedding   vector({dim}) NOT NULL
                    )
                """).format(
                    table=self._tbl,
                    dim=sql.SQL(str(int(self.dimension))),
                )
            )
            self.conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {idx} ON {table} "
                    "USING hnsw (embedding vector_cosine_ops)"
                ).format(idx=self._idx_hnsw, table=self._tbl)
            )
            self.conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {idx} ON {table} (document_id)").format(
                    idx=self._idx_doc, table=self._tbl
                )
            )

    def _run(self, fn):
        import psycopg

        with self._lock:
            for attempt in range(2):
                try:
                    self._connect()
                    return fn(self.conn)
                except (psycopg.OperationalError, psycopg.InterfaceError):
                    if self.conn is not None:
                        try:
                            self.conn.close()
                        except Exception:
                            pass
                        self.conn = None
                    if attempt == 1:
                        raise

    def upsert(self, ids, embeddings, documents, metadatas):
        import numpy as np
        from psycopg import sql

        rows = [
            (i, m["document_id"], m["type"], m.get("page"), d,
             json.dumps(m, ensure_ascii=False), np.array(e, dtype=np.float32))
            for i, e, d, m in zip(ids, embeddings, documents, metadatas)
        ]
        stmt = sql.SQL("""
            INSERT INTO {table} (id, document_id, type, page, contenu, metadata, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                document_id = EXCLUDED.document_id, type = EXCLUDED.type,
                page = EXCLUDED.page, contenu = EXCLUDED.contenu,
                metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding
        """).format(table=self._tbl)

        def _op(conn):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(stmt, rows)

        self._run(_op)

    def delete_document(self, document_id):
        from psycopg import sql

        stmt = sql.SQL("DELETE FROM {table} WHERE document_id = %s").format(table=self._tbl)
        self._run(lambda conn: conn.execute(stmt, (document_id,)))

    def query(self, embedding, k=5, types=None, corpus_document_ids=None):
        import numpy as np
        from psycopg import sql

        vector = np.array(embedding, dtype=np.float32)
        filters, filter_params = [], []
        if types:
            filters.append(sql.SQL("type = ANY(%s)"))
            filter_params.append(types)
        if corpus_document_ids is not None:
            if not corpus_document_ids:
                return []
            filters.append(sql.SQL("metadata->>'corpus_document_id' = ANY(%s)"))
            filter_params.append(corpus_document_ids)
        where = sql.SQL("WHERE ") + sql.SQL(" AND ").join(filters) if filters else sql.SQL("")
        params = [vector, *filter_params, vector, k]
        stmt = sql.SQL("""
            SELECT id, contenu, metadata, 1 - (embedding <=> %s) AS similarity
            FROM {table} {where}
            ORDER BY embedding <=> %s
            LIMIT %s
        """).format(table=self._tbl, where=where)
        rows = self._run(lambda conn: conn.execute(stmt, params).fetchall())
        return [
            {"id": r[0], "document": r[1], "metadata": r[2], "similarity": float(r[3])}
            for r in rows
        ]

    def count(self):
        from psycopg import sql

        stmt = sql.SQL("SELECT count(*) FROM {table}").format(table=self._tbl)
        return self._run(lambda conn: conn.execute(stmt).fetchone()[0])

    def has_document(self, document_id):
        from psycopg import sql

        stmt = sql.SQL("SELECT 1 FROM {table} WHERE document_id = %s LIMIT 1").format(
            table=self._tbl
        )
        return self._run(lambda conn: conn.execute(stmt, (document_id,)).fetchone() is not None)

    def has_corpus_document(self, document_id, corpus_document_id):
        from psycopg import sql

        stmt = sql.SQL(
            "SELECT 1 FROM {table} WHERE document_id = %s "
            "AND metadata->>'corpus_document_id' = %s LIMIT 1"
        ).format(table=self._tbl)
        return self._run(
            lambda conn: conn.execute(stmt, (document_id, corpus_document_id)).fetchone() is not None
        )

    def list_documents(self):
        from psycopg import sql

        stmt = sql.SQL("""
            SELECT document_id, min(metadata->>'pdf'), count(*)
            FROM {table} GROUP BY document_id
        """).format(table=self._tbl)
        rows = self._run(lambda conn: conn.execute(stmt).fetchall())
        return [{"document_id": r[0], "pdf": r[1], "elements": r[2]} for r in rows]

    def close(self) -> None:
        with self._lock:
            if self.conn is not None and not self.conn.closed:
                self.conn.close()
            self.conn = None

    def export_all(self) -> tuple[list[str], list[list[float]], list[str], list[dict]]:
        from psycopg import sql

        stmt = sql.SQL("SELECT id, embedding, contenu, metadata FROM {table}").format(table=self._tbl)
        rows = self._run(lambda conn: conn.execute(stmt).fetchall())
        ids = [r[0] for r in rows]
        embs = [list(map(float, r[1])) for r in rows]
        docs = [r[2] for r in rows]
        metas = [r[3] for r in rows]
        return ids, embs, docs, metas


def migrate_store(source_backend: str = "chroma", target_backend: str = "pgvector") -> dict:
    """Migrer sans suppression tous les vecteurs et métadonnées d'un backend à l'autre."""
    src = get_store(source_backend)
    dst = get_store(target_backend)
    ids, embs, docs, metas = src.export_all()
    if ids:
        dst.upsert(ids, embs, docs, metas)
    return {
        "source": src.backend,
        "target": dst.backend,
        "migrated_elements": len(ids),
        "target_total": dst.count(),
    }


@lru_cache(maxsize=2)
def _create_store(backend: str) -> VectorStore:
    if backend == "pgvector":
        return PGVectorStore()
    if backend == "chroma":
        return ChromaStore()
    raise ValueError(f"VECTOR_BACKEND inconnu : {backend!r} (chroma | pgvector)")


def get_store(backend: str | None = None) -> VectorStore:
    target = (backend or get_active_backend()).strip().lower()
    return _create_store(target)
