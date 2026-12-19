import pymupdf

from src.corpus import corpus_pdf_path, load_active_documents
from src.rag.chain import build_answer
from src.rag.schemas import LLMDraftAnswer


def test_citation_keeps_real_manufacturer_page_and_excerpt():
    document = load_active_documents()[0]
    with pymupdf.open(corpus_pdf_path(document)) as pdf:
        page_number, text = next(
            (number, page.get_text("text").strip())
            for number, page in enumerate(pdf, start=1)
            if page.get_text("text").strip()
        )

    source = {
        "doc_id": document["document_id"],
        "chunk_id": f"{document['document_id']}:p{page_number}",
        "title": document["title"],
        "manufacturer": document["manufacturer"],
        "version": document["version"],
        "page": page_number,
        "type": "texte",
        "text": text,
    }
    answer = build_answer(
        LLMDraftAnswer(answer="Extrait vérifié.", cited_sources=["S1"], uncertainty="faible"),
        [source],
        model=None,
        latency={},
    )

    assert answer.grounded
    assert answer.citations[0].manufacturer == document["manufacturer"]
    assert answer.citations[0].page == page_number
    assert answer.citations[0].excerpt == text[:400]
