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


class _LLM:
    """Double : compte les appels et rend une réponse sûre d'elle."""
    calls = 0

    def with_structured_output(self, *_a, **_k):
        from langchain_core.runnables import RunnableLambda

        def run(_):
            _LLM.calls += 1
            return LLMDraftAnswer(answer="Réponse [S1].", cited_sources=["S1"], uncertainty="faible")
        return RunnableLambda(run)


def _answer_with_score(monkeypatch, score, extra="", question="Question ?"):
    from src.rag import chain

    src = {"doc_id": "d", "chunk_id": "c", "title": "T", "manufacturer": "SKF", "version": "1", "page": 12,
           "type": "texte", "text": "x", "excerpt": "x", "rerank_score": score}
    monkeypatch.setattr(chain.hybrid, "search", lambda *a, **k: chain.hybrid.SearchResult([src], reranker="multi"))
    _LLM.calls = 0
    return chain.answer_question(question, {"email": "p", "role": "technicien"}, llm=_LLM(), extra_context=extra)


def test_off_topic_question_is_refused_without_calling_the_llm(monkeypatch):
    a = _answer_with_score(monkeypatch, -5.0)
    assert _LLM.calls == 0 and not a.grounded and not a.citations and a.uncertainty == "elevee"
    assert "ne contiennent pas" in a.answer


def test_weak_sources_are_never_presented_as_certain(monkeypatch):
    assert _answer_with_score(monkeypatch, -1.0).uncertainty == "moyenne"
    assert _answer_with_score(monkeypatch, 4.0).uncertainty == "faible"
    assert _answer_with_score(monkeypatch, -5.0, question="Ouvrir un ticket pour PMP-101 : fuite").grounded
    assert _answer_with_score(monkeypatch, -5.0, extra="photo d'une pompe").grounded      # photo : seuil non applicable


def test_weak_score_asks_whether_the_question_is_about_maintenance(monkeypatch):
    from types import SimpleNamespace

    from src.rag import chain

    class Llm(_LLM):
        verdict, topic_calls = "GENERAL", 0

        def invoke(self, _):
            Llm.topic_calls += 1
            if Llm.verdict is None:
                raise RuntimeError("Ollama indisponible")
            return SimpleNamespace(content=Llm.verdict)

    def ask(score, verdict):
        src = {"doc_id": "d", "chunk_id": "c", "title": "T", "manufacturer": "SKF", "version": "1", "page": 12,
               "type": "texte", "text": "x", "excerpt": "x", "rerank_score": score}
        monkeypatch.setattr(chain.hybrid, "translate_query", lambda *a, **k: "")
        monkeypatch.setattr(chain.hybrid, "search",
                            lambda *a, **k: chain.hybrid.SearchResult([src], reranker="multi"))
        monkeypatch.setattr(chain, "get_llm", lambda *a, **k: Llm())
        Llm.verdict, Llm.topic_calls, _LLM.calls = verdict, 0, 0
        return chain.answer_question("Question ?", {"email": "p", "role": "technicien"})

    refused = ask(-1.0, "GENERAL")
    assert not refused.grounded and "ne contiennent pas" in refused.answer and _LLM.calls == 0
    assert ask(-1.0, "TECHNICAL").grounded
    assert ask(-3.2, "TECHNICAL").grounded                           # score très faible : la vérification décide
    assert ask(-1.0, None).grounded                                  # vérification en panne : le seuil décide
    assert not ask(-3.2, None).grounded
    assert ask(4.0, "GENERAL").grounded and Llm.topic_calls == 0     # bon score : aucune question de plus
