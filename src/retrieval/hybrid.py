"""
Recherche hybride MaintiDoc sur PGVector — backend UNIQUE de FastAPI, Streamlit,
de l'agent LangGraph et du serveur MCP.

    question (FR/EN)
      ├─ traduction en mots-clés anglais (glossaire + LLM optionnel) : le corpus est en anglais
      ├─ routage : filtre strict si fabricant ou équipement nommé, simple bonus sinon
      ├─ 1. BGE-M3 multilingue sur les passages de page (Qdrant)
      ├─ 2. BM25 sur les mêmes passages (src/retrieval/lexical.py)
      ├─ 3. plein texte IDF sur les fragments PGVector (texte, tableaux, descriptions de figures)
      ├─ 4. recherche dense CLIP ViT-B-32 (cosinus, index HNSW pgvector)
      ├─ fusion Reciprocal Rank Fusion au niveau de la PAGE
      └─ reranking multilingue des 10 premières pages (repli : ordre de fusion)

Les fragments indexés (21 679) ne sont PAS recalculés : cette couche lit la
table existante ``maintidoc_clip_vit_b32``.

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

RRF_K = 10
ROLES = ("lecteur", "technicien", "responsable")
TEXT_TYPES = ["texte", "tableau", "description_image"]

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


def explicit_families(text: str, equipment_id: str | None = None) -> list[str]:
    """Familles désignées sans ambiguïté : fabricant nommé ou identifiant d'équipement."""
    fams = []
    if equipment_id:
        fam = EQUIPMENT_FAMILY.get(equipment_id.split("-")[0].upper())
        if fam:
            fams.append(fam)
    low = (text or "").lower()
    for name, fam in MANUFACTURER_FAMILY.items():       # fabricant nommé : prioritaire
        if name in low and fam not in fams:
            fams.append(fam)
    return fams


def route_families(text: str, equipment_id: str | None = None) -> list[str]:
    """Familles explicites, sinon familles suggérées par le vocabulaire (indice, pas un filtre : « vis » ou
    « roue » existent dans les trois manuels)."""
    return explicit_families(text, equipment_id) or [fam for fam, pat in FAMILY_PATTERNS.items() if pat.search(text or "")]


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


def _query_terms(text: str) -> list[str]:
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", _strip_accents(text or ""))]
    words = [w for w in dict.fromkeys(words) if w not in FR_STOPWORDS and w not in LEXICAL_NOISE][:24]
    return words


def lexical_search(query_en: str, corpus_ids: list[str], k: int = 30,
                   types: list[str] | None = None) -> list[dict]:
    """Plein texte pondéré par IDF sur les fragments (texte, tableaux, descriptions de figures)."""
    from src.retrieval import lexical

    terms = _query_terms(query_en)
    return lexical.search_fragments(terms, corpus_ids, types or TEXT_TYPES, k) if terms and corpus_ids else []


def passage_search(query_en: str, corpus_ids: list[str], k: int = 30) -> list[dict]:
    """BM25 sur les passages de page (~110 mots)."""
    from src.retrieval import lexical

    terms = _query_terms(query_en)
    return lexical.search_passages(terms, corpus_ids, k) if terms and corpus_ids else []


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
    page, _ = checked_page(meta)
    if meta.get("type") != "texte" or not page:
        return fragment
    stem = Path(meta.get("pdf") or "").stem
    page_file = meta.get("source") or f"data/processed/{stem}/pages/page_{page:03d}.txt"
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
    reranker: str = "none"                       # reranker réellement appliqué


@lru_cache(maxsize=1)
def _printed_labels() -> dict[str, list[str]]:
    """Numéros IMPRIMÉS des pages quand ils diffèrent de la page du PDF (manuel SKF : p. 79 du PDF = « 75 »)."""
    return json.loads(Path(__file__).with_name("page_labels.json").read_text(encoding="utf-8"))


def checked_page(meta: dict) -> tuple[int | None, str | None]:
    """(page physique, numéro imprimé si différent). None si la page est absente ou hors du document :
    elle est alors annoncée comme non établie, jamais devinée."""
    doc_id = meta.get("corpus_document_id")
    count = next((d.get("page_count") for d in load_active_documents() if d["document_id"] == doc_id), None)
    try:
        page = int(meta.get("page"))
    except (TypeError, ValueError):
        return None, None
    if page < 1 or (count and page > count):
        return None, None
    labels = _printed_labels().get(doc_id, [])
    label = labels[page - 1] if page <= len(labels) else None
    return page, label if label and label != str(page) else None


def _to_source(row: dict, score: float) -> dict:
    meta = row["metadata"] if isinstance(row["metadata"], dict) else json.loads(row["metadata"])
    typ = meta.get("type", "texte")
    page, label = checked_page(meta)
    return {
        "chunk_id": row["id"],
        "doc_id": meta.get("corpus_document_id") or meta.get("document_id"),
        "pdf": meta.get("pdf") or meta.get("filename"),
        "title": meta.get("title") or meta.get("pdf"),
        "manufacturer": meta.get("manufacturer"),
        "version": meta.get("version"),
        "page": page,
        "page_label": label,
        "type": typ if typ in TEXT_TYPES else "texte",
        "excerpt": (row.get("document") or "").strip(),
        "text": page_context(meta, row.get("document") or ""),
        "image": meta.get("image") if typ in ("tableau", "description_image") else None,
        "figure_id": meta.get("image") if typ == "description_image" else None,
        "equipment_id": None,
        "family": meta.get("equipment_family"),
        "score": round(score, 5),
    }


def _page_key(row: dict) -> tuple:
    page, _ = checked_page(row["metadata"])
    return (row["metadata"].get("corpus_document_id"), page if page else row["id"])


def fuse_pages(weighted_lists: list[tuple[list[dict], float]], boosted: set[str] = frozenset(),
               k: int = RRF_K) -> list[tuple[list[dict], float]]:
    """Reciprocal Rank Fusion au niveau de la PAGE : [(lignes de la page, la plus utile d'abord), score].

    PGVector, les passages BM25 et Qdrant n'ont pas les mêmes identifiants de fragments : fusionner par
    fragment n'additionnait jamais leurs scores, alors qu'ils désignent la même page.
    """
    score: dict[tuple, float] = {}
    rows: dict[tuple, list[tuple[float, dict]]] = {}
    for lst, weight in weighted_lists:
        rank: dict[tuple, int] = {}
        for row in lst:
            key = _page_key(row)
            first = key not in rank
            r = rank.setdefault(key, len(rank) + 1)
            if first:
                score[key] = score.get(key, 0.0) + weight / (k + r)
            rows.setdefault(key, []).append((weight / (k + r) if first else 0.0, row))
    for key in score:
        if key[0] in boosted:
            score[key] *= 1 + FAMILY_BOOST
    return [([row for _, row in sorted(rows[key], key=lambda t: -t[0])], s)
            for key, s in sorted(score.items(), key=lambda t: -t[1])]


def _page_sources(fused: list[tuple[list[dict], float]], k: int, max_tables: int | None = 2) -> list[dict]:
    """Une source par page : meilleur passage en base, puis tableau / figure / extrait de la même page."""
    out = []
    for rows, score in fused:
        src = _to_source(rows[0], score)
        if src["type"] == "tableau" and max_tables is not None \
                and sum(s["type"] == "tableau" for s in out) >= max_tables:
            text_row = next((r for r in rows if r["metadata"].get("type") == "texte"), None)
            if text_row is None:
                continue                                   # gros tableaux SKF : 2 au maximum
            src = _to_source(text_row, score)
        src["content_types"] = [src["type"]]
        for row in rows:
            typ, extra = row["metadata"].get("type", "texte"), (row.get("document") or "").strip()
            if row["id"] == src["chunk_id"] or not extra or (typ == "texte" and extra[:40] in src["text"]):
                continue
            if typ == "description_image" and not src["figure_id"]:
                src["figure_id"], src["image"] = row["metadata"].get("image"), src["image"] or row["metadata"].get("image")
            if typ == "tableau" and not src["image"]:
                src["image"] = row["metadata"].get("image")
            if typ not in src["content_types"]:
                src["content_types"].append(typ)
            if len(src["text"]) < CONTEXT_CHARS:
                tag = {"tableau": "[Tableau] ", "description_image": "[Figure] "}.get(typ, "")
                src["text"] += "\n…\n" + tag + extra
        out.append(src)
        if len(out) >= k:
            break
    return out


def _keep_best_section(sources: list[dict], fused, query_en: str, corpus_ids: list[str], k: int) -> list[dict]:
    """Garantir la DERNIÈRE place à la section dont le titre répond à la question, si elle manque.

    Un passage du milieu de la section « 14. Maintaining the pump » ne contient pas son titre : le reranker
    l'écarte. Le classement des autres pages n'est pas modifié.
    """
    from src.retrieval import lexical

    section = lexical.best_section(_query_terms(query_en), corpus_ids)
    if section is None or any((s["doc_id"], s["page"]) == section[:2] for s in sources):
        return sources
    hit = next((f for f in fused if _page_key(f[0][0]) == section[:2]), None)
    extra = _page_sources([hit], 1) if hit else []
    if extra:
        extra[0]["section"] = section[2]
    return (sources[:k - 1] + extra) if extra else sources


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


# Réglages choisis sur VAL (89 questions) et un échantillon TRAIN (160), jamais sur TEST : reports/RETRIEVAL_V2.md
WEIGHTS = {"bge": 3.0, "passages": 1.0, "fragments": 0.5, "clip": 0.25}
FAMILY_BOOST = 0.1                                       # famille suggérée par le vocabulaire : léger bonus
CONTEXT_CHARS = 1500
RERANK_POOL = {"multi": 10, "base": 20, "adapted": 20}
RERANK = os.getenv("RAG_RERANK", "multi")                # multi | none | base | adapted
HYBRID_QDRANT = os.getenv("HYBRID_QDRANT", "auto")      # auto | on | off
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


def search(query: str | None, role: str, *, image_path=None, k: int = 6, rerank: str | None = None,
           equipment_id: str | None = None, candidates: int = 60, use_images: bool = False,
           query_en: str | None = None, families: list[str] | None = None,
           types: list[str] | None = None) -> SearchResult:
    """Recherche hybride filtrée par le corpus actif et le rôle (refus par défaut)."""
    timings: dict[str, float] = {}
    if role not in ROLES or not query:
        return SearchResult(sources=[])
    rerank = rerank or RERANK
    t0 = time.perf_counter()
    query_en = query_en or glossary_translate(query) or query
    # Fabricant nommé, équipement ou choix de l'appelant : filtre strict. Simple vocabulaire : bonus.
    strict = families if families is not None else explicit_families(query, equipment_id)
    docs = documents_for(strict)
    corpus_ids = [d["document_id"] for d in docs]
    hinted = set() if strict else {d["document_id"] for d in documents_for(route_families(query))}
    boosted = hinted if len(hinted) < len(docs) else set()

    def timed(name, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        timings[name] = round((time.perf_counter() - t) * 1000)
        return out

    lists = [(timed("dense_ms", dense_search, query_en, corpus_ids, candidates, types), WEIGHTS["clip"]),
             (timed("lexical_ms", lexical_search, query_en, corpus_ids, candidates, types), WEIGHTS["fragments"])]
    if types is None or "texte" in types:                # les passages de page sont du texte
        lists.append((timed("passages_ms", passage_search, query_en, corpus_ids, candidates), WEIGHTS["passages"]))
        if _qdrant_enabled():
            try:
                from src.vectorstore import qdrant_bge

                bge_query = query if QDRANT_QUERY == "original" else query_en   # BGE-M3 est multilingue
                lists.append((timed("qdrant_bge_m3_ms", qdrant_bge.search, bge_query, corpus_ids, candidates),
                              WEIGHTS["bge"]))
            except Exception as exc:      # Qdrant/BGE-M3 indisponible : fusion sans cette liste
                timings["qdrant_failed"] = 1
                logging.getLogger(__name__).warning("Qdrant/BGE-M3 indisponible : %s", exc)
    lists.sort(key=lambda t: -t[1])
    fused = fuse_pages(lists, boosted)
    max_tables = 2 if types is None else None
    if rerank in RERANK_POOL:
        pool = _page_sources(fused, max(k, RERANK_POOL[rerank]), max_tables)
        t = time.perf_counter()
        try:
            from src.reranking.reranker import rerank as cross_rerank

            # « multi » lit la question d'origine et le passage exact ; base/adapted sont anglophones
            sources = (cross_rerank(query, pool, kind=rerank, text_key="excerpt") if rerank == "multi"
                       else cross_rerank(query_en, pool, kind=rerank, text_key="text"))[:k]
            timings["rerank_ms"] = round((time.perf_counter() - t) * 1000)
        except Exception as exc:          # modèle absent : ordre de fusion conservé, signalé
            sources = pool[:k]
            timings["rerank_failed"] = 1
            logging.getLogger(__name__).warning("reranking indisponible : %s", exc)
    else:
        sources = _page_sources(fused, k, max_tables)
    if types is None:
        sources = _keep_best_section(sources, fused, query_en, corpus_ids, k)
    img_hits = image_search(role, query=query_en, k=3, families=strict) if use_images else []
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000)
    return SearchResult(sources=sources, timings_ms=timings, image_hits=img_hits, query_en=query_en,
                        documents=[d["manufacturer"] for d in docs],
                        reranker=rerank if "rerank_ms" in timings else "none")


def _encode_photo(emb, path) -> list[float]:
    """Photo complétée en carré blanc : CLIP rogne le centre et perdrait les bords d'une photo allongée.

    Mesuré sur 58 figures altérées, hors scénarios : bonne page 33 -> 37, bon manuel 55 -> 56.
    """
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
    side = max(im.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return emb.encode_image(square)


def warm_up() -> None:
    """Charger modèles et index en arrière-plan : la première question n'attend pas (~60 s à froid)."""
    def load():
        try:
            search("maintenance", "lecteur", k=1)
        except Exception as exc:
            logging.getLogger(__name__).warning("Préchargement incomplet : %s", exc.__class__.__name__)

    threading.Thread(target=load, name="retrieval-warm-up", daemon=True).start()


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
        vec = _encode_photo(emb, p or image_path)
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
