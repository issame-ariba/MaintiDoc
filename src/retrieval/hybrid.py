"""
Recherche hybride MaintiDoc sur PGVector — backend UNIQUE de FastAPI, Streamlit,
de l'agent LangGraph et du serveur MCP.

    question (FR/EN)
      ├─ traduction en mots-clés anglais (glossaire + LLM optionnel) : le corpus est en anglais
      ├─ routage documentaire (Grundfos / Atlas Copco / SKF) selon les termes ou l'équipement
      ├─ 1. recherche dense CLIP ViT-B-32 (cosinus, index HNSW pgvector)
      ├─ 2. recherche plein texte PostgreSQL (tsvector 'english', ts_rank_cd)
      └─ fusion Reciprocal Rank Fusion (k = 60), regroupement par page,
         contexte étendu lu dans le fichier de la page (citation = document + page exacte)

Les fragments indexés (21 679) ne sont PAS recalculés : cette couche lit la
table existante ``maintidoc_clip_vit_b32``. Seul un index GIN plein texte est
ajouté (migration additive, idempotente).

Chaque source renvoyée porte : doc_id, title, manufacturer, version, page,
type, text (contexte), excerpt (fragment exact), image éventuelle.
"""

from __future__ import annotations

import logging
import os
import json
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from src.config import COLLECTION_NAME
from src.corpus import load_active_documents
from src.utils.paths import existing_project_file

RRF_K = 60
ROLES = ("lecteur", "technicien", "responsable")
TEXT_TYPES = ["texte", "tableau", "description_image"]
_fts_lock = threading.Lock()
_fts_ready = False

# ---------------------------------------------------------------------------
# Routage documentaire
# ---------------------------------------------------------------------------
FAMILY_PATTERNS = {
    "pumps": re.compile(r"grundfos|\bpomp|\bpump|\bcr[inbt]?\b|centrifug|garniture|shaft seal|"
                        r"impeller|roue|amor[cç]age|priming|cavitation", re.I),
    "compressors": re.compile(r"atlas|compres|air comprim|compressed air|s[ée]cheur|dryer|"
                              r"condensat|condensate|vis\b|screw", re.I),
    "bearings": re.compile(r"\bskf\b|roulement|bearing|palier|graiss|grease|lubrifi|lubricat|"
                           r"montage|d[ée]montage|mounting|dismounting|alignement|alignment", re.I),
}
MANUFACTURER_FAMILY = {"grundfos": "pumps", "atlas": "compressors", "skf": "bearings"}
EQUIPMENT_FAMILY = {"PMP": "pumps", "CMP": "compressors", "BRG": "bearings", "RLT": "bearings"}

# Glossaire FR -> EN (le corpus est en anglais ; CLIP et le plein texte 'english' aussi)
GLOSSARY = {
    "maintenance préventive": "preventive maintenance", "maintenance corrective": "corrective maintenance",
    "entretien": "maintenance service", "maintenance": "maintenance", "pompe": "pump", "pompes": "pumps",
    "centrifuge": "centrifugal", "multicellulaire": "multistage", "compresseur": "compressor",
    "compresseurs": "compressors", "roulement": "bearing", "roulements": "bearings", "palier": "bearing",
    "paliers": "bearings", "graissage": "lubrication grease", "lubrification": "lubrication",
    "graisse": "grease", "huile": "oil", "vidange": "oil change drain", "fuite": "leakage leak",
    "garniture mécanique": "mechanical shaft seal", "garniture": "shaft seal", "joint": "seal gasket",
    "étanchéité": "seal", "vibration": "vibration", "vibrations": "vibration", "bruit": "noise",
    "température": "temperature", "surchauffe": "overheating", "pression": "pressure",
    "débit": "flow", "filtre": "filter", "filtres": "filters", "sécheur": "dryer",
    "condensat": "condensate", "purge": "drain", "panne": "fault failure", "pannes": "faults",
    "dépannage": "troubleshooting fault finding", "diagnostic": "diagnosis fault finding",
    "cause": "cause", "causes": "causes", "défaut": "fault", "usure": "wear", "inspection": "inspection",
    "contrôle": "check inspection", "contrôler": "check", "nettoyage": "cleaning",
    "remplacement": "replacement", "remplacer": "replace", "montage": "mounting",
    "démontage": "dismounting", "alignement": "alignment", "intervalle": "interval",
    "intervalles": "intervals", "démarrage": "start-up", "arrêt": "shutdown stop", "gel": "frost",
    "protection": "protection", "moteur": "motor", "arbre": "shaft", "accouplement": "coupling",
    "amorçage": "priming", "purger": "vent", "sécurité": "safety", "opérations": "operations",
    "principales": "main", "fréquence": "frequency", "consommation": "consumption", "énergie": "energy",
    "rendement": "efficiency", "endommagement": "damage", "dommages": "damage", "jeu": "clearance",
    "serrage": "tightening torque", "couple": "torque", "chauffage": "heating", "stockage": "storage",
    "installation": "installation", "nettoyer": "clean", "colmaté": "clogged", "bouché": "clogged",
    "air comprimé": "compressed air", "système": "system", "condensats": "condensate",
    "purger les condensats": "condensate drain", "purge des condensats": "condensate drain",
    "fuites d'air": "air leaks", "point de rosée": "dew point", "séparateur": "separator",
    "refroidissement": "cooling", "refroidisseur": "cooler", "soupape": "valve", "vanne": "valve",
    "clapet": "valve", "courroie": "belt", "graisser": "grease relubrication", "regraissage": "relubrication",
    "durée de vie": "service life", "défaillance": "failure", "défaillances": "failures",
    "surveillance": "condition monitoring", "écaillage": "spalling flaking", "corrosion": "corrosion",
    "désalignement": "misalignment", "chauffer": "heating", "monter": "mount", "démonter": "dismount",
}
# Termes non discriminants une fois le document choisi (pollueraient le plein texte)
LEXICAL_NOISE = {"grundfos", "atlas", "copco", "skf", "main", "operations", "operation", "system",
                 "systeme", "manual", "document", "documents", "quelles", "quels", "what", "which",
                 "how", "the", "and", "for", "with", "pumps", "compressed", "air"}
FR_STOPWORDS = set("""a au aux avec ce ces cette dans de des du elle en et est il ils je la le les leur
lors ou où par pas pour qu que quel quelle quelles quels qui sa se ses son sur un une vos votre nous vous
d l j n s c t y comment faut il-faut doit doivent sont faire quoi quand principale principales""".split())


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def glossary_translate(question: str) -> str:
    """Traduction déterministe des termes de maintenance (hors-ligne, sans LLM)."""
    q = (question or "").lower()
    out = []
    for fr in sorted(GLOSSARY, key=len, reverse=True):
        if fr in q:
            out.append(GLOSSARY[fr])
            q = q.replace(fr, " ")
    for w in re.findall(r"[a-zA-Z0-9\-]{3,}", _strip_accents(q)):
        if w.lower() not in FR_STOPWORDS:
            out.append(w)
    return " ".join(dict.fromkeys(" ".join(out).split()))


def route_families(text: str, equipment_id: str | None = None) -> list[str]:
    fams = []
    if equipment_id:
        fam = EQUIPMENT_FAMILY.get(equipment_id.split("-")[0].upper())
        if fam:
            fams.append(fam)
    low = (text or "").lower()
    for name, fam in MANUFACTURER_FAMILY.items():       # fabricant nommé : prioritaire
        if name in low and fam not in fams:
            fams.append(fam)
    if fams:
        return fams
    return [fam for fam, pat in FAMILY_PATTERNS.items() if pat.search(text or "")]


def documents_for(families: list[str] | None) -> list[dict]:
    docs = load_active_documents()
    if not families:
        return docs
    sel = [d for d in docs if d.get("equipment_family") in families]
    return sel or docs


# ---------------------------------------------------------------------------
# Accès PGVector
# ---------------------------------------------------------------------------
def _store():
    from src.vectorstore.stores import get_store

    return get_store("pgvector")


def ensure_fulltext_index() -> None:
    """Index GIN plein texte (additif, idempotent)."""
    global _fts_ready
    if _fts_ready:
        return
    with _fts_lock:
        if _fts_ready:
            return
        from psycopg import sql

        store = _store()
        store._run(lambda c: c.execute(sql.SQL(
            "CREATE INDEX IF NOT EXISTS {idx} ON {t} USING gin (to_tsvector('english', coalesce(contenu, '')))"
        ).format(idx=sql.Identifier(f"{COLLECTION_NAME}_fts"), t=sql.Identifier(COLLECTION_NAME))))
        _fts_ready = True


def _tsquery_terms(text: str) -> str:
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", _strip_accents(text or ""))]
    words = [w for w in dict.fromkeys(words) if w not in FR_STOPWORDS and w not in LEXICAL_NOISE][:24]
    return " | ".join(words)


@lru_cache(maxsize=2048)
def _term_df(term: str, corpus_key: str) -> tuple[int, int]:
    """(nb de fragments contenant le terme, nb total) dans les documents ciblés."""
    from psycopg import sql

    ids = corpus_key.split("|")
    stmt = sql.SQL("""
        SELECT count(*) FILTER (WHERE to_tsvector('english', coalesce(contenu,'')) @@ to_tsquery('english', %s)),
               count(*)
        FROM {t} WHERE metadata->>'corpus_document_id' = ANY(%s)
    """).format(t=sql.Identifier(COLLECTION_NAME))
    df, n = _store()._run(lambda c: c.execute(stmt, (term, ids)).fetchone())
    return int(df), int(n)


# Variantes que le stemmer « english » de PostgreSQL ne rapproche pas : « maintenance » -> 'mainten',
# « maintain(ing) » -> 'maintain'. Sans cela, « 14. Maintaining the pump » (Grundfos p. 23) ne répond
# pas à une question sur la « maintenance ».
STEM_VARIANTS = {"maintenance": "maintain", "maintain": "maintenance", "maintaining": "maintenance"}


def _expand_term(term: str) -> str:
    alt = STEM_VARIANTS.get(term.lower())
    return f"({term}|{alt})" if alt else term


def lexical_search(query_en: str, corpus_ids: list[str], k: int = 30,
                   types: list[str] | None = None) -> list[dict]:
    """Plein texte PostgreSQL pondéré par IDF (les termes rares pèsent davantage)."""
    import math

    terms = [_expand_term(w) for w in _tsquery_terms(query_en).split(" | ") if w]
    if not terms or not corpus_ids:
        return []
    from psycopg import sql

    ensure_fulltext_index()
    key = "|".join(sorted(corpus_ids))
    weighted = []
    for term in terms:
        try:
            df, n = _term_df(term, key)
        except Exception:
            continue
        if df == 0:
            continue
        weighted.append((term, math.log(1 + n / df)))
    if not weighted:
        return []
    weighted.sort(key=lambda tw: -tw[1])
    weighted = weighted[:10]
    score = sql.SQL(" + ").join(
        sql.SQL("(CASE WHEN tsv @@ to_tsquery('english', {t}) THEN {w} ELSE 0 END)").format(
            t=sql.Literal(term), w=sql.Literal(round(w, 4))) for term, w in weighted)
    stmt = sql.SQL("""
        SELECT id, contenu, metadata, ({score}) AS rank FROM (
            SELECT id, contenu, metadata, to_tsvector('english', coalesce(contenu,'')) AS tsv
            FROM {t}
            WHERE to_tsvector('english', coalesce(contenu,'')) @@ to_tsquery('english', %s)
              AND metadata->>'corpus_document_id' = ANY(%s) AND type = ANY(%s)
        ) s ORDER BY rank DESC, length(contenu) DESC LIMIT %s
    """).format(score=score, t=sql.Identifier(COLLECTION_NAME))
    rows = _store()._run(lambda c: c.execute(
        stmt, (" | ".join(t for t, _ in weighted), corpus_ids, types or TEXT_TYPES, k)).fetchall())
    return [{"id": r[0], "document": r[1], "metadata": r[2], "similarity": float(r[3])} for r in rows]


def dense_search(query_en: str, corpus_ids: list[str], k: int = 30,
                 types: list[str] | None = None) -> list[dict]:
    if not corpus_ids:
        return []
    from src.embeddings.clip_embedder import get_embedder

    vec = get_embedder().encode_text(query_en)
    return _store().query(vec, k=k, types=types or TEXT_TYPES, corpus_document_ids=corpus_ids)


# ---------------------------------------------------------------------------
# Contexte de page (citation exacte, contexte suffisant pour le LLM)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=512)
def _page_text(source_path: str) -> str:
    p = existing_project_file(source_path)
    return p.read_text(encoding="utf-8", errors="replace") if p else ""


def page_context(meta: dict, fragment: str, window: int = 900) -> str:
    """Passage élargi autour du fragment, lu dans le fichier texte de la page."""
    fragment = (fragment or "").strip()
    if meta.get("type") != "texte":
        return fragment
    stem = Path(meta.get("pdf", "")).stem
    page_file = meta.get("source") or f"data/processed/{stem}/pages/page_{int(meta.get('page', 0)):03d}.txt"
    text = _page_text(page_file)
    if not text:
        return fragment
    norm = re.sub(r"\s+", " ", text)
    head = re.sub(r"\s+", " ", fragment)[:50]
    pos = norm.find(head) if head else -1
    if pos < 0:
        return fragment
    start = max(0, pos - window // 3)
    return ("…" if start else "") + norm[start:start + window].strip() + "…"


# ---------------------------------------------------------------------------
# Fusion et format des sources
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    sources: list[dict]
    timings_ms: dict = field(default_factory=dict)
    image_hits: list[dict] = field(default_factory=list)
    query_en: str = ""
    documents: list[str] = field(default_factory=list)


def _to_source(row: dict, score: float) -> dict:
    meta = row["metadata"] if isinstance(row["metadata"], dict) else json.loads(row["metadata"])
    typ = meta.get("type", "texte")
    return {
        "chunk_id": row["id"],
        "doc_id": meta.get("corpus_document_id") or meta.get("document_id"),
        "pdf": meta.get("pdf") or meta.get("filename"),
        "title": meta.get("title") or meta.get("pdf"),
        "manufacturer": meta.get("manufacturer"),
        "version": meta.get("version"),
        "page": int(meta.get("page") or 0),
        "page_label": meta.get("page_label"),
        "type": typ if typ in TEXT_TYPES else "texte",
        "excerpt": (row.get("document") or "").strip(),
        "text": page_context(meta, row.get("document") or ""),
        "image": meta.get("image") if typ in ("tableau", "description_image") else None,
        "figure_id": meta.get("image") if typ == "description_image" else None,
        "equipment_id": None,
        "family": meta.get("equipment_family"),
        "score": round(score, 5),
    }


def rrf_fuse(*ranked_lists: list[dict], key: str = "id", k: int = RRF_K) -> list[tuple[dict, float]]:
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            kid = item[key]
            scores[kid] = scores.get(kid, 0.0) + 1.0 / (k + rank)
            items.setdefault(kid, item)
    return sorted(((items[i], s) for i, s in scores.items()), key=lambda t: -t[1])


def _group_by_page(fused: list[tuple[dict, float]], k: int) -> list[dict]:
    """Un résultat par page (tableaux à part) : citations non redondantes.

    La description d'une figure est fusionnée avec le texte de sa page : une page ne doit pas
    occuper deux places du top-k (texte + description), au détriment d'autres pages pertinentes.
    """
    out, seen = [], {}
    for row, score in fused:
        src = _to_source(row, score)
        key = (src["doc_id"], src["page"], "tableau" if src["type"] == "tableau" else "page")
        if key in seen:
            prev = seen[key]
            if prev["type"] == "description_image" and src["type"] == "texte":
                # le texte de la page devient la base ; la description reste jointe
                desc = prev["excerpt"]
                prev.update({k: src[k] for k in ("chunk_id", "type", "excerpt", "text")})
                if desc and desc[:40] not in prev["text"]:
                    prev["text"] += "\n…\n[Figure] " + desc
                continue
            if src["type"] == "description_image" and not prev.get("figure_id"):
                prev["figure_id"], prev["image"] = src["figure_id"], prev.get("image") or src["image"]
            if src["excerpt"] and src["excerpt"][:40] not in prev["text"] and len(prev["text"]) < 1800:
                prev["text"] += "\n…\n" + src["excerpt"]
            continue
        if src["type"] == "tableau" and sum(s["type"] == "tableau" for s in out) >= 2:
            continue                       # gros tableaux SKF : 2 au maximum
        seen[key] = src
        out.append(src)
        if len(out) >= k:
            break
    return out


def translate_query(question: str, use_llm: bool = False, llm=None) -> str:
    base = glossary_translate(question)
    if not use_llm:
        return base
    try:
        from src.rag.chain import rewrite_query_llm

        llm_q = rewrite_query_llm(question, llm=llm)
        return f"{llm_q} {base}".strip() if llm_q else base
    except Exception:
        return base


RERANK_POOL = 20
HYBRID_QDRANT = os.getenv("HYBRID_QDRANT", "auto")      # auto | on | off
QDRANT_WEIGHT = int(os.getenv("QDRANT_WEIGHT", "2"))     # poids RRF BGE-M3 (réglé sur VAL : 2 garde la démo Grundfos p. 23)
QDRANT_QUERY = os.getenv("QDRANT_QUERY", "original")     # original (BGE-M3 multilingue) | en (requête traduite)
_qdrant_state: dict = {}


def _qdrant_enabled() -> bool:
    """Troisième liste BGE-M3/Qdrant : « on », « off », ou « auto » (si la collection existe, vérifié 1 fois/min)."""
    if HYBRID_QDRANT == "off":
        return False
    if HYBRID_QDRANT == "on":
        return True
    now = time.time()
    if now - _qdrant_state.get("checked", 0) > 60:
        try:
            from src.vectorstore import qdrant_bge

            _qdrant_state.update(checked=now, ok=qdrant_bge.available())
        except Exception:
            _qdrant_state.update(checked=now, ok=False)
    return _qdrant_state["ok"]


def search(query: str | None, role: str, *, image_path=None, k: int = 6, rerank: str = "none",
           equipment_id: str | None = None, candidates: int = 40, use_images: bool = False,
           query_en: str | None = None, families: list[str] | None = None,
           types: list[str] | None = None) -> SearchResult:
    """Recherche hybride filtrée par le corpus actif et le rôle (refus par défaut)."""
    timings: dict[str, float] = {}
    if role not in ROLES or not query:
        return SearchResult(sources=[])
    t0 = time.perf_counter()
    query_en = query_en or glossary_translate(query) or query
    families = families if families is not None else route_families(query, equipment_id)
    docs = documents_for(families)
    corpus_ids = [d["document_id"] for d in docs]
    t = time.perf_counter()
    dense = dense_search(query_en, corpus_ids, candidates, types)
    timings["dense_ms"] = round((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    lexical = lexical_search(query_en, corpus_ids, candidates, types)
    timings["lexical_ms"] = round((time.perf_counter() - t) * 1000)
    lists = [lexical, lexical, dense]   # plein texte plus précis que CLIP sur des fragments : poids double
    if _qdrant_enabled():
        t = time.perf_counter()
        try:
            from src.vectorstore import qdrant_bge

            bge_query = query if QDRANT_QUERY == "original" else query_en   # BGE-M3 est multilingue
            lists += [qdrant_bge.search(bge_query, corpus_ids, candidates)] * QDRANT_WEIGHT
            timings["qdrant_bge_m3_ms"] = round((time.perf_counter() - t) * 1000)
        except Exception as exc:          # Qdrant/BGE-M3 indisponible : fusion sans cette liste
            timings["qdrant_failed"] = 1
            logging.getLogger(__name__).warning("Qdrant/BGE-M3 indisponible : %s", exc)
    fused = rrf_fuse(*lists)
    if rerank in ("base", "adapted"):
        # Reranking cross-encoder (initial ou adapté aux manuels) sur 20 pages candidates, requête anglaise
        pool = _group_by_page(fused, max(k, RERANK_POOL))
        t = time.perf_counter()
        try:
            from src.reranking.reranker import rerank as cross_rerank

            sources = cross_rerank(query_en, pool, kind=rerank, text_key="text")[:k]
            timings["rerank_ms"] = round((time.perf_counter() - t) * 1000)
        except Exception as exc:          # modèle absent : ordre de fusion conservé, signalé
            sources = pool[:k]
            timings["rerank_failed"] = 1
            logging.getLogger(__name__).warning("reranking indisponible : %s", exc)
    else:
        sources = _group_by_page(fused, k)
    img_hits = image_search(role, query=query_en, k=3, families=families) if use_images else []
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000)
    return SearchResult(sources=sources, timings_ms=timings, image_hits=img_hits, query_en=query_en,
                        documents=[d["manufacturer"] for d in docs])


def image_search(role: str, query: str | None = None, image_path=None, k: int = 5,
                 equipment_id: str | None = None, families: list[str] | None = None) -> list[dict]:
    """Recherche visuelle CLIP : texte -> figures ou photo -> figures."""
    if role not in ROLES or (query is None and image_path is None):
        return []
    from src.embeddings.clip_embedder import get_embedder

    if families is None:
        families = route_families(query or "", equipment_id) if query else []
    corpus_ids = [d["document_id"] for d in documents_for(families)]
    emb = get_embedder()
    if image_path is not None:
        p = existing_project_file(image_path) if isinstance(image_path, str) else image_path
        vec = emb.encode_image(p or image_path)
    else:
        vec = emb.encode_text(query)
    rows = _store().query(vec, k=k * 3, types=["image", "description_image"], corpus_document_ids=corpus_ids)
    out, seen = [], set()
    for r in rows:
        meta = r["metadata"]
        path = meta.get("image")
        if not path or path in seen or existing_project_file(path) is None:
            continue
        seen.add(path)
        out.append({"figure_id": path, "doc_id": meta.get("corpus_document_id"), "pdf": meta.get("pdf"),
                    "title": meta.get("title"), "manufacturer": meta.get("manufacturer"),
                    "page": int(meta.get("page") or 0), "image": path,
                    "caption": meta.get("description") or meta.get("caption") or "",
                    "score": round(float(r["similarity"]), 4), "equipment_id": None})
        if len(out) >= k:
            break
    return out


def figures_on_pages(pages: list[tuple[str, int]], limit: int = 4) -> list[dict]:
    """Figures (images extraites) situées sur les pages citées."""
    if not pages:
        return []
    from psycopg import sql

    conds = sql.SQL(" OR ").join(
        sql.SQL("(metadata->>'corpus_document_id' = %s AND page = %s)") for _ in pages)
    params = [x for p in pages for x in p]
    stmt = sql.SQL("SELECT DISTINCT ON (metadata->>'image') metadata FROM {t} WHERE type = 'image' AND ({c}) "
                   "LIMIT %s").format(t=sql.Identifier(COLLECTION_NAME), c=conds)
    rows = _store()._run(lambda c: c.execute(stmt, (*params, limit * 2)).fetchall())
    out = []
    for (meta,) in rows:
        if existing_project_file(meta.get("image")) is None:
            continue
        out.append({"figure_id": meta["image"], "doc_id": meta.get("corpus_document_id"),
                    "page": int(meta.get("page") or 0), "image": meta["image"],
                    "caption": meta.get("caption") or meta.get("description") or ""})
        if len(out) >= limit:
            break
    return out


def index_stats() -> dict:
    """Comptage par document du corpus actif (santé / interface)."""
    store = _store()
    active = {d["filename"]: d for d in load_active_documents()}
    docs = [d for d in store.list_documents() if d["pdf"] in active]
    return {"backend": "PGVector", "table": COLLECTION_NAME,
            "total_elements": sum(d["elements"] for d in docs),
            "documents": [{"manufacturer": active[d["pdf"]]["manufacturer"], "pdf": d["pdf"],
                           "elements": d["elements"]} for d in docs]}
