"""Citations de pages vérifiables : passages, tableaux, figures, photo ; cohérence PGVector / Qdrant / fichiers.

Tout est comparé aux PDF réels et à l'index réel, sans échantillonnage : l'ancien test n'examinait que 120
fragments par manuel et n'avait pas vu 2 005 fragments SKF décalés de 4 pages.
"""

from __future__ import annotations

import re

import pymupdf
import pytest

from scripts.audit_pages import audit_document
from src.corpus import corpus_pdf_path, load_active_documents
from src.database.connection import get_connection
from src.rag.chain import build_answer
from src.rag.schemas import LLMDraftAnswer
from src.retrieval import hybrid, lexical
from src.utils.paths import existing_project_file

SKF = "skf-bearing-maintenance-handbook"
DOCS = {d["manufacturer"]: d for d in load_active_documents()}


def _file_page(path: str) -> int:
    return int(re.search(r"page_(\d+)", path)[1])


@pytest.mark.parametrize("manufacturer", list(DOCS))
def test_every_indexed_element_is_on_its_real_pdf_page(manufacturer):
    with get_connection() as conn:
        res = audit_document(conn, DOCS[manufacturer])
    assert not res["moves"], [(r, p, t) for r, p, t, _ in res["moves"][:5]]
    assert not res["files"], res["files"]
    for kind, c in res["count"].items():
        assert not set(c) - {"correct", "non vérifiable"}, (kind, dict(c))
        assert c["non vérifiable"] <= 0.03 * sum(c.values()), (kind, dict(c))


def test_audit_still_detects_text_shifted_by_four_pages():
    """Les pages lues par OCR sont « non vérifiables » ; cela ne doit pas masquer le décalage SKF d'origine."""

    class Shifted:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, query, params):
            rows = [(rid, typ, page - 4, txt, {**meta, "page": page - 4}) if typ == "texte" and page > 4
                    else (rid, typ, page, txt, meta) for rid, typ, page, txt, meta in
                    self.conn.execute(query, params).fetchall()]
            return type("Rows", (), {"fetchall": lambda _: rows})()

    with get_connection() as conn:
        res = audit_document(Shifted(conn), DOCS["SKF"])
    assert res["count"]["texte"]["mauvaise page"] > 0.9 * sum(res["count"]["texte"].values()), dict(res["count"]["texte"])


def test_qdrant_passages_come_from_the_page_they_cite():
    from src.vectorstore import qdrant_bge

    if not qdrant_bge.available():
        pytest.skip("Qdrant / BGE-M3 indisponible")
    pages = {(p["doc"]["document_id"], p["page"], p["window"]): p["text"] for p in qdrant_bge.page_passages()}
    points, offset = [], None
    while True:
        batch, offset = qdrant_bge.client().scroll(qdrant_bge.COLLECTION, limit=500, offset=offset, with_payload=True)
        points += batch
        if offset is None:
            break
    bad = [p.payload["page"] for p in points
           if pages.get((p.payload["corpus_document_id"], p.payload["page"], p.payload["window"])) != p.payload["text"]]
    assert len(points) == len(pages) and not bad, (len(points), len(pages), bad[:10])


def test_text_citation_can_be_checked_in_the_pdf():
    s = hybrid.search("Comment monter un roulement par chauffage ?", "technicien", k=3).sources[0]
    doc = DOCS[s["manufacturer"]]
    squash = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())      # noqa: E731
    with pymupdf.open(corpus_pdf_path(doc)) as pdf:
        page = squash(pdf[s["page"] - 1].get_text())
        words = [w for w in re.findall(r"[a-z]{5,}", s["excerpt"].lower())]
        assert sum(w in page for w in words) / len(words) >= 0.9
        assert s["page_label"] in (None, pdf[s["page"] - 1].get_label())


def test_table_search_returns_tables_with_their_page():
    found = hybrid.search("relubrication intervals grease", "technicien", types=["tableau"], k=5).sources
    assert len(found) == 5 and {s["type"] for s in found} == {"tableau"}
    for s in found:
        assert s["image"] and _file_page(s["image"]) == s["page"] and existing_project_file(s["image"])


def test_figure_search_returns_figures_with_their_page():
    hits = hybrid.image_search("technicien", query="centrifugal pump sectional drawing", k=3, families=["pumps"])
    assert hits
    with pymupdf.open(corpus_pdf_path(DOCS["Grundfos"])) as pdf:
        for h in hits:
            assert _file_page(h["image"]) == h["page"] and pdf[h["page"] - 1].get_images(full=True)


def test_wide_photo_keeps_its_borders(tmp_path):
    from PIL import Image

    seen = {}

    class Spy:
        def encode_image(self, img):
            seen["img"] = img
            return [0.0]

    Image.new("RGB", (400, 100), "red").save(tmp_path / "large.png")
    hybrid._encode_photo(Spy(), tmp_path / "large.png")
    assert seen["img"].size == (400, 400) and seen["img"].getpixel((0, 200)) == (255, 0, 0)


@pytest.mark.parametrize("page", [None, 0, -3, 9999, "?"])
def test_impossible_page_is_never_invented(page):
    assert hybrid.checked_page({"corpus_document_id": SKF, "page": page}) == (None, None)
    src = hybrid._to_source({"id": "x", "document": "Texte", "metadata": {
        "corpus_document_id": SKF, "manufacturer": "SKF", "title": "SKF", "page": page, "type": "texte"}}, 1.0)
    a = build_answer(LLMDraftAnswer(answer="Graisser [S1].", cited_sources=["S1"], uncertainty="faible"), [src],
                     "m", {}, with_figures=False)
    assert a.citations[0].page is None and "page non établie" in a.answer
    assert a.uncertainty == "elevee" and a.documents[0].pages == []


def test_printed_page_number_is_shown_when_it_differs():
    from src.ui.common import page_label

    assert hybrid.checked_page({"corpus_document_id": SKF, "page": 79}) == (79, "75")
    assert page_label({"page": 79, "page_label": "75"}) == "page 79 du PDF (n° imprimé 75)"
    assert page_label({"page": None}) == "page non établie"


def test_same_page_found_by_two_indexes_adds_up():
    row = lambda i, p: {"id": i, "document": i, "metadata": {"corpus_document_id": SKF, "page": p}}  # noqa: E731
    fused = hybrid.fuse_pages([([row("pg:1", 10), row("pg:2", 20)], 1.0), ([row("qd:9", 20), row("qd:8", 30)], 1.0)])
    assert fused[0][0][0]["metadata"]["page"] == 20 and len(fused[0][0]) == 2


def test_ambiguous_word_does_not_exclude_a_manual_but_a_manufacturer_does():
    assert len(hybrid.search("couple de serrage des vis", "technicien").documents) == 3
    assert hybrid.search("couple de serrage des vis Grundfos", "technicien").documents == ["Grundfos"]


def test_section_title_is_kept_in_results():
    q = "Quelles sont les principales opérations de maintenance préventive d'une pompe centrifuge Grundfos ?"
    assert 23 in [s["page"] for s in hybrid.search(q, "technicien", k=6).sources]     # « 14. Maintaining the pump »


def test_missing_reranker_keeps_the_fusion_order(monkeypatch):
    from src.reranking import reranker

    def absent(*_a, **_k):
        raise OSError("modèle absent")

    monkeypatch.setattr(reranker, "get_reranker", absent)
    q = "Comment évacuer les condensats ?"
    res = hybrid.search(q, "technicien", rerank="multi")
    assert res.timings_ms["rerank_failed"] == 1
    assert [s["page"] for s in res.sources] == [s["page"] for s in hybrid.search(q, "technicien", rerank="none").sources]


def test_figure_descriptions_match_indexed_figures():
    with get_connection() as conn:
        orphans = conn.execute(
            "SELECT count(*) FROM maintidoc_clip_vit_b32 d WHERE type='description_image' AND NOT EXISTS ("
            "SELECT 1 FROM maintidoc_clip_vit_b32 i WHERE i.type='image' AND i.metadata->>'image'=d.metadata->>'image' "
            "AND i.page=d.page)").fetchone()[0]
    assert orphans == 0


def test_lexical_index_is_reused_between_questions():
    assert lexical.get_index() is lexical.get_index()
