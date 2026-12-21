"""
Index lexical en mémoire, construit une fois par processus à partir des lexèmes PostgreSQL.

Trois listes en sortent :
    fragments : texte, tableaux et descriptions de figures de PGVector, score = somme des IDF des termes
                présents (même classement que l'ancienne requête SQL, qui recalculait to_tsvector sur toute la
                table à chaque terme : jusqu'à 23 s par question) ;
    passages  : fenêtres de page de ~110 mots (les mêmes que Qdrant), score BM25 ;
    titres    : titres de section (« 14. Maintaining the pump »), pour les questions qui visent une section.

La racinisation reste celle de PostgreSQL (« english »). L'index est relu si le nombre de fragments change.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from src.config import COLLECTION_NAME, PROCESSED_DIR

K1, B = 1.2, 0.5
MAX_TERMS = 10
CHECK_EVERY_S = 60

# Variantes que le stemmer « english » ne rapproche pas : « maintenance » -> 'mainten', « maintain(ing) » ->
# 'maintain'. Sans cela, « 14. Maintaining the pump » (Grundfos p. 23) ne répond pas à « maintenance ».
STEM_VARIANTS = {"maintenance": "maintain", "maintain": "maintenance", "maintaining": "maintenance"}

NUMBERED_TITLE = re.compile(r"^\d{1,2}(\.\d{1,2}){0,3}\.?\s+[A-Z][A-Za-z ,'()/-]{3,70}$")
TOP_TITLE = re.compile(r"^[A-Z][A-Za-z ,'()/-]{4,60}$")

_lock = threading.Lock()
_state: dict = {}


def _run(stmt: str, params: tuple = ()):
    from src.vectorstore.stores import get_store

    return get_store("pgvector")._run(lambda c: c.execute(stmt, params).fetchall())


@lru_cache(maxsize=4096)
def lexemes(term: str) -> frozenset[str]:
    words = [term] + ([STEM_VARIANTS[term]] if term in STEM_VARIANTS else [])
    return frozenset(x for w in words for x in
                     _run("SELECT tsvector_to_array(to_tsvector('english', %s))", (w,))[0][0])


class _Index:
    def __init__(self, count: int):
        self.count = count
        self.rows = _run(f"SELECT id, contenu, metadata, type FROM {COLLECTION_NAME} WHERE type <> 'image'")
        self.docs = [r[2].get("corpus_document_id") for r in self.rows]
        pos = {r[0]: i for i, r in enumerate(self.rows)}
        self.post: dict[str, set[int]] = defaultdict(set)
        for rid, lex in _run(f"SELECT id, tsvector_to_array(to_tsvector('english', coalesce(contenu,''))) "
                             f"FROM {COLLECTION_NAME} WHERE type <> 'image'"):
            for x in lex:
                if rid in pos:
                    self.post[x].add(pos[rid])

        from src.vectorstore.qdrant_bge import page_passages, passage_metadata

        passages = page_passages()
        self.passages = [{"id": f"passage:{p['doc']['document_id']}:{p['page']}:{p['window']}",
                          "document": p["text"], "metadata": passage_metadata(p)} for p in passages]
        self.pdocs = [p["doc"]["document_id"] for p in passages]
        self.ptf: dict[str, dict[int, int]] = defaultdict(dict)
        length: Counter = Counter()
        if passages:
            for o, lex, n in _run("SELECT o, l.lexeme, cardinality(l.positions) FROM unnest(%s::text[]) WITH "
                                  "ORDINALITY u(t, o), LATERAL unnest(to_tsvector('english', t)) l",
                                  ([p["text"] for p in passages],)):
                self.ptf[lex][o - 1] = n
                length[o - 1] += n
        self.length, self.avg = length, (sum(length.values()) / len(passages) if passages else 1.0)


    def load_titles(self) -> None:
        from src.corpus import load_active_documents

        self.titles = []                                  # (document, page, titre)
        self.title_post: dict[str, set[int]] = defaultdict(set)
        for d in load_active_documents():
            for f in sorted((PROCESSED_DIR / Path(d["filename"]).stem / "pages").glob("page_*.txt")):
                lines = [x.strip() for x in f.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
                found = [x for x in lines if NUMBERED_TITLE.match(x)] + [x for x in lines[:3] if TOP_TITLE.match(x)]
                self.titles += [(d["document_id"], int(f.stem.split("_")[1]), t) for t in dict.fromkeys(found)]
        if self.titles:
            for o, lex in _run("SELECT o, tsvector_to_array(to_tsvector('english', t)) FROM unnest(%s::text[]) "
                               "WITH ORDINALITY u(t, o)", ([t[2] for t in self.titles],)):
                for x in lex:
                    self.title_post[x].add(o - 1)


def get_index() -> _Index:
    now = time.time()
    idx = _state.get("index")
    if idx and now - _state["checked"] < CHECK_EVERY_S:
        return idx
    with _lock:
        idx = _state.get("index")
        if idx and time.time() - _state["checked"] < CHECK_EVERY_S:
            return idx
        count = _run(f"SELECT count(*) FROM {COLLECTION_NAME}")[0][0]
        if idx is None or idx.count != count:
            idx = _Index(count)
            idx.load_titles()
        _state.update(index=idx, checked=time.time())
        return idx


def search_fragments(terms: list[str], corpus_ids: list[str], types: list[str], k: int) -> list[dict]:
    idx, ids = get_index(), set(corpus_ids)
    allowed = {i for i, d in enumerate(idx.docs) if d in ids}
    weighted = []
    for t in terms:
        hits = set().union(*(idx.post.get(x, ()) for x in lexemes(t))) & allowed if lexemes(t) else set()
        if hits:
            weighted.append((math.log(1 + len(allowed) / len(hits)), hits))
    weighted.sort(key=lambda w: -w[0])
    score: Counter = Counter()
    for w, hits in weighted[:MAX_TERMS]:
        for i in hits:
            if idx.rows[i][3] in types:
                score[i] += w
    top = sorted(score, key=lambda i: (-round(score[i], 4), -len(idx.rows[i][1] or ""), idx.rows[i][0]))[:k]
    return [{"id": idx.rows[i][0], "document": idx.rows[i][1], "metadata": idx.rows[i][2],
             "similarity": round(score[i], 4)} for i in top]


def search_passages(terms: list[str], corpus_ids: list[str], k: int) -> list[dict]:
    """BM25 sur les fenêtres de page."""
    idx, ids = get_index(), set(corpus_ids)
    n_pass, score = len(idx.passages), Counter()
    for t in terms:
        tf: Counter = Counter()
        for x in lexemes(t):
            for i, n in idx.ptf.get(x, {}).items():
                tf[i] += n
        if not tf:
            continue
        idf = math.log(1 + (n_pass - len(tf) + .5) / (len(tf) + .5))
        for i, n in tf.items():
            if idx.pdocs[i] in ids:
                score[i] += idf * n * (K1 + 1) / (n + K1 * (1 - B + B * idx.length[i] / idx.avg))
    return [{**idx.passages[i], "similarity": round(s, 4)} for i, s in score.most_common(k)]


def best_section(terms: list[str], corpus_ids: list[str]) -> tuple[str, int, str] | None:
    """(document, page, titre) de la section dont le titre reprend au moins deux termes de la question."""
    idx, ids = get_index(), set(corpus_ids)
    score, matched = Counter(), Counter()
    for t in terms:
        hits = set().union(*(idx.title_post.get(x, ()) for x in lexemes(t))) if lexemes(t) else set()
        for i in hits:
            if idx.titles[i][0] in ids:
                score[i] += math.log(1 + len(idx.titles) / len(hits))
                matched[i] += 1
    good = [i for i in score if matched[i] >= 2]
    return idx.titles[max(good, key=lambda i: score[i] / math.sqrt(len(idx.titles[i][2].split())))] if good else None
