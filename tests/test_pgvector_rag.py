"""Index PGVector réel (aucune réindexation), alignement des pages et recherche sur les 3 manuels."""

from __future__ import annotations

import re

import pymupdf
import pytest

from src.config import COLLECTION_NAME
from src.corpus import corpus_pdf_path, load_active_documents
from src.database.connection import get_connection
from src.retrieval import hybrid
from src.utils.paths import existing_project_file

# Éléments issus de l'indexation d'origine (texte, tableaux, images, descriptions initiales) : 21 679.
# Les descriptions de figures ajoutées ensuite (scripts/describe_missing_figures.py) s'y ajoutent seules.
EXPECTED = {"grundfos-cr-cri-crn-crt-installation-operating-instructions": 733,
            "atlas-copco-compressed-air-manual-9th-edition": 2239,
            "skf-bearing-maintenance-handbook": 18707}
BASE_TOTAL = 21679
# Sur une autre machine, l'index est reconstruit (python -m src.indexing.indexer) : les comptes peuvent légèrement
# différer (descriptions Qwen2.5-VL facultatives, versions de PyMuPDF). L'index de référence reste vérifié à
# l'élément près ; un index reconstruit doit rester à moins de 2 % de la référence pour chaque manuel.
REBUILT_TOLERANCE = 0.02


def _is_reference_index(rows: dict, added: dict) -> bool:
    return sum(rows.values()) - sum(added.values()) == BASE_TOTAL
ADDED_DESCRIPTIONS_SQL = (f"SELECT metadata->>'corpus_document_id', count(*) FROM {COLLECTION_NAME} "
                          "WHERE metadata ? 'description_model' GROUP BY 1")


@pytest.fixture(scope="module")
def conn():
    with get_connection() as c:
        yield c


def test_pgvector_extension_and_dimension(conn):
    assert conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
    dim = conn.execute(f"SELECT vector_dims(embedding) FROM {COLLECTION_NAME} LIMIT 1").fetchone()[0]
    assert dim == 512                                              # CLIP ViT-B-32


def test_index_contains_exactly_the_three_documents(conn):
    rows = dict(conn.execute(f"SELECT metadata->>'corpus_document_id', count(*) FROM {COLLECTION_NAME} "
                             "GROUP BY 1").fetchall())
    added = dict(conn.execute(ADDED_DESCRIPTIONS_SQL).fetchall())
    base = {d: rows[d] - added.get(d, 0) for d in rows}
    assert set(base) == set(EXPECTED)
    if _is_reference_index(rows, added):
        assert base == EXPECTED                                            # rien supprimé ni modifié
    else:
        for d, n in EXPECTED.items():                                      # index reconstruit
            assert abs(base[d] - n) <= REBUILT_TOLERANCE * n, (d, base[d], n)
    assert not conn.execute(f"SELECT 1 FROM {COLLECTION_NAME} WHERE metadata->>'pdf' ILIKE '%attention%' "
                            "LIMIT 1").fetchone()


def test_index_stats_matches_active_corpus():
    s = hybrid.index_stats()
    with get_connection() as c:
        added = dict(c.execute(ADDED_DESCRIPTIONS_SQL).fetchall())
        rows = dict(c.execute(f"SELECT metadata->>'corpus_document_id', count(*) FROM {COLLECTION_NAME} "
                              "GROUP BY 1").fetchall())
    assert s["backend"] == "PGVector" and s["total_elements"] == sum(rows.values())
    if _is_reference_index(rows, added):
        assert s["total_elements"] == BASE_TOTAL + sum(added.values())
    assert {d["manufacturer"] for d in s["documents"]} == {"Grundfos", "Atlas Copco", "SKF"}


def test_pages_within_document_bounds(conn):
    for d in load_active_documents():
        lo, hi = conn.execute(f"SELECT min(page), max(page) FROM {COLLECTION_NAME} "
                              "WHERE metadata->>'corpus_document_id' = %s", (d["document_id"],)).fetchone()
        assert 1 <= lo and hi <= d["page_count"], d["manufacturer"]


@pytest.mark.parametrize("doc_id", list(EXPECTED))
def test_text_fragments_are_on_their_physical_pdf_page(conn, doc_id):
    """Chaque fragment texte apparaît sur la page PDF indiquée (régression du bug page_label SKF)."""
    doc = next(d for d in load_active_documents() if d["document_id"] == doc_id)
    words = lambda s: set(re.findall(r"[a-z]{4,}", (s or "").lower()))   # noqa: E731
    with pymupdf.open(corpus_pdf_path(doc)) as pdf:
        pages = [words(pdf[i].get_text()) for i in range(pdf.page_count)]
    rows = conn.execute(f"SELECT page, contenu FROM {COLLECTION_NAME} WHERE metadata->>'corpus_document_id'=%s "
                        "AND type='texte' AND length(contenu) > 150 ORDER BY id LIMIT 120", (doc_id,)).fetchall()
    good = total = 0
    for page, text in rows:
        w = words(text)
        if len(w) < 8 or not any(pages):
            continue
        total += 1
        best = max(len(w & p) for p in pages)
        good += len(w & pages[page - 1]) >= best
    assert total >= 30 and good / total >= 0.95, f"{good}/{total}"


def test_image_paths_in_index_exist_or_are_handled(conn):
    paths = [r[0] for r in conn.execute(f"SELECT DISTINCT metadata->>'image' FROM {COLLECTION_NAME} "
                                        "WHERE type='image' LIMIT 200").fetchall()]
    assert paths and all(not re.match(r"^[A-Za-z]:\\", p) for p in paths)          # chemins relatifs
    found = sum(existing_project_file(p) is not None for p in paths)
    assert found / len(paths) >= 0.95


def test_routing_by_manufacturer_and_equipment():
    assert hybrid.route_families("pompe centrifuge Grundfos") == ["pumps"]
    assert hybrid.route_families("sécheur d'air comprimé") == ["compressors"]
    assert hybrid.route_families("roulement SKF") == ["bearings"]
    assert hybrid.route_families("panne", "CMP-204") == ["compressors"]


def test_glossary_translation():
    en = hybrid.glossary_translate("Quelles sont les opérations de maintenance préventive d'une pompe ?")
    assert "preventive maintenance" in en and "pump" in en


@pytest.mark.parametrize("question,query_en,manufacturer,pages", [
    ("Quelles sont les principales opérations de maintenance préventive d'une pompe centrifuge Grundfos ?",
     "preventive maintenance centrifugal pump checks regular intervals shaft seal", "Grundfos", {21, 22, 23}),
    ("Comment évacuer les condensats d'une installation d'air comprimé Atlas Copco ?",
     "condensate drain water separator compressed air", "Atlas Copco", {47, 74, 77}),
    ("Comment monter un roulement par chauffage selon SKF ?",
     "mounting bearing heating induction heater hot mounting", "SKF", set(range(60, 90))),
])
def test_hybrid_search_returns_relevant_pages(question, query_en, manufacturer, pages):
    res = hybrid.search(question, "technicien", k=6, query_en=query_en)
    assert res.sources and {s["manufacturer"] for s in res.sources} == {manufacturer}
    assert pages & {s["page"] for s in res.sources}, [s["page"] for s in res.sources]
    for s in res.sources:
        assert s["doc_id"] in EXPECTED and s["title"] and s["version"] and s["page"] >= 1


def test_search_denied_without_valid_role():
    assert hybrid.search("pump maintenance", "inconnu").sources == []
    assert hybrid.search("pump maintenance", None).sources == []


def test_visual_search_returns_existing_figures():
    hits = hybrid.image_search("technicien", query="centrifugal pump sectional drawing", k=3, families=["pumps"])
    assert hits and all(existing_project_file(h["image"]) for h in hits)
    img = existing_project_file(hits[0]["image"])
    again = hybrid.image_search("technicien", image_path=img, k=3, families=["pumps"])
    assert again[0]["image"] == hits[0]["image"]                     # image -> elle-même en premier
