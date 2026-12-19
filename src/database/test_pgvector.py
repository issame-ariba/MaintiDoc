"""Test d'intégration pour la base vectorielle PostgreSQL + pgvector."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from src.vectorstore.stores import get_active_backend, get_store, set_active_backend


def run_tests() -> None:
    store = get_store("pgvector")
    assert store.backend == "PGVector"

    initial_count = store.count()
    docs = store.list_documents()
    print(f"Connexion OK | backend={store.backend} | éléments={initial_count} | docs={len(docs)}")

    # 1. Upsert + lecture + suppression d'un document temporaire
    test_doc_id = "__test_pgvector_roundtrip__"
    test_id = f"{test_doc_id}:texte:1:0"
    vec = [0.0] * 512
    vec[0] = 1.0

    store.delete_document(test_doc_id)
    store.upsert(
        ids=[test_id],
        embeddings=[vec],
        documents=["Test unitaire PGVectorStore"],
        metadatas=[{"document_id": test_doc_id, "type": "texte", "page": 1, "pdf": "test.pdf"}],
    )
    assert store.has_document(test_doc_id), "has_document() devrait retourner True"
    assert store.count() == initial_count + 1

    res = store.query(vec, k=3, types=["texte"])
    assert any(r["id"] == test_id and r["similarity"] > 0.99 for r in res)

    # 2. Requête parallèle (simule les appels parallèles d'outils LangGraph)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(store.query, vec, 2, ["texte"])
        f2 = pool.submit(store.query, vec, 2, ["texte"])
        assert len(f1.result()) >= 1 and len(f2.result()) >= 1

    # 3. Nettoyage
    store.delete_document(test_doc_id)
    assert not store.has_document(test_doc_id)
    assert store.count() == initial_count

    # 4. Vérification reconnexion après fermeture forcée
    store.conn.close()
    assert store.count() == initial_count

    # 5. Vérification bascule dynamique de backend
    prev = get_active_backend()
    set_active_backend("chroma")
    assert get_store().backend == "ChromaDB"
    set_active_backend("pgvector")
    assert get_store().backend == "PGVector"
    set_active_backend(prev)

    print("Tous les tests PGVectorStore ont réussi.")


if __name__ == "__main__":
    run_tests()
