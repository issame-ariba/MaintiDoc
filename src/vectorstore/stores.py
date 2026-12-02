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
from abc import ABC, abstractmethod
from functools import lru_cache

from src.config import CHROMA_DIR, COLLECTION_NAME, VECTOR_BACKEND


class VectorStore(ABC):
    backend: str = "?"

    @abstractmethod
    def upsert(self, ids, embeddings, documents, metadatas) -> None: ...

    @abstractmethod
    def delete_document(self, document_id: str) -> None: ...

    @abstractmethod
    def query(self, embedding, k: int = 5, types: list[str] | None = None) -> list[dict]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def has_document(self, document_id: str) -> bool: ...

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

    def query(self, embedding, k=5, types=None):
        total = self.collection.count()
        if total == 0:
            return []
        options = {}
        if types:
            options["where"] = (
                {"type": types[0]} if len(types) == 1 else {"type": {"$in": types}}
            )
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


# ----------------------------------------------------------------------------
class PGVectorStore(VectorStore):
    backend = "PGVector"

    def __init__(self, table=COLLECTION_NAME, dimension: int = 512):
        from pgvector.psycopg import register_vector

        from src.database.connection import get_connection

        self.table = table
        self.conn = get_connection()
        self.conn.autocommit = True
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                id          TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                type        TEXT NOT NULL,
                page        INTEGER,
                contenu     TEXT,
                metadata    JSONB,
                embedding   vector({dimension}) NOT NULL
            )""")
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
            f"USING hnsw (embedding vector_cosine_ops)"
        )
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS {table}_doc ON {table} (document_id)")

    def upsert(self, ids, embeddings, documents, metadatas):
        import numpy as np

        rows = [
            (i, m["document_id"], m["type"], m.get("page"), d,
             json.dumps(m, ensure_ascii=False), np.array(e, dtype=np.float32))
            for i, e, d, m in zip(ids, embeddings, documents, metadatas)
        ]
        with self.conn.cursor() as cur:
            cur.executemany(f"""
                INSERT INTO {self.table} (id, document_id, type, page, contenu, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    document_id = EXCLUDED.document_id, type = EXCLUDED.type,
                    page = EXCLUDED.page, contenu = EXCLUDED.contenu,
                    metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding
            """, rows)

    def delete_document(self, document_id):
        self.conn.execute(f"DELETE FROM {self.table} WHERE document_id = %s", (document_id,))

    def query(self, embedding, k=5, types=None):
        import numpy as np

        vector = np.array(embedding, dtype=np.float32)
        where, params = "", [vector]
        if types:
            where = "WHERE type = ANY(%s)"
            params.append(types)
        params.extend([vector, k])
        rows = self.conn.execute(f"""
            SELECT id, contenu, metadata, 1 - (embedding <=> %s) AS similarity
            FROM {self.table} {where}
            ORDER BY embedding <=> %s
            LIMIT %s
        """, params).fetchall()
        return [
            {"id": r[0], "document": r[1], "metadata": r[2], "similarity": float(r[3])}
            for r in rows
        ]

    def count(self):
        return self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    def has_document(self, document_id):
        return self.conn.execute(
            f"SELECT 1 FROM {self.table} WHERE document_id = %s LIMIT 1", (document_id,)
        ).fetchone() is not None

    def list_documents(self):
        rows = self.conn.execute(f"""
            SELECT document_id, min(metadata->>'pdf'), count(*)
            FROM {self.table} GROUP BY document_id
        """).fetchall()
        return [{"document_id": r[0], "pdf": r[1], "elements": r[2]} for r in rows]


@lru_cache(maxsize=2)
def get_store(backend: str = VECTOR_BACKEND) -> VectorStore:
    if backend == "pgvector":
        return PGVectorStore()
    if backend == "chroma":
        return ChromaStore()
    raise ValueError(f"VECTOR_BACKEND inconnu : {backend!r} (chroma | pgvector)")
