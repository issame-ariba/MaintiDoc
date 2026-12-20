"""
Jeu d'adaptation du reranker sur les TROIS manuels réels du corpus actif
(Grundfos CR/CRI/CRN/CRT, Atlas Copco Compressed Air Manual, SKF Bearing
Maintenance Handbook) — feuille de route, étape 2 (L2.3 / L2.5).

Construction (reproductible, graine fixe, reprise possible) :
  1. Passages : texte des pages (data/processed/<pdf>/pages/page_NNN.txt), découpé
     en fenêtres de ~110 mots ; seuls les passages rédigés (pas les tableaux de
     références) sont retenus.
  2. Requêtes : un LLM local (Qwen3:14b puis Qwen2.5-VL:3b, via Ollama) rédige 3
     questions de technicien (2 en français, 1 en anglais) auxquelles le passage
     répond ; le modèle utilisé est conservé pour chaque passage.
  3. Vérification automatique : Qwen3 fournit aussi la traduction anglaise de
     chaque question ; elle n'est gardée que si au moins deux termes techniques de
     cette version apparaissent dans le passage ; sinon elle est rejetée et comptée.
  4. Négatifs difficiles : 4 passages les plus proches en TF-IDF provenant d'une
     AUTRE page (écart > 1 page ou autre manuel) et non quasi-identiques au positif.
  5. Séparation PAR PAGE (aucune page partagée entre ensembles) : ~80 % train,
     ~10 % val, ~10 % test.

Ces PDF alimentent le RAG et l'adaptation du reranker uniquement : Qwen3 n'est
ni entraîné ni affiné sur ces documents.

Usage :
    python -m src.reranking.manuals build      # génère / complète le jeu (Qwen3)
    python -m src.reranking.manuals stats
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests

from src.config import OLLAMA_BASE_URL, PROJECT_ROOT
from src.corpus import load_active_documents

OUT_DIR = PROJECT_ROOT / "data" / "reranking" / "manuals"
DATASET_FILE = OUT_DIR / "dataset.jsonl"
STATS_FILE = OUT_DIR / "dataset_stats.json"
QUESTIONS_CACHE = OUT_DIR / "questions_cache.jsonl"
SEED = 13
N_NEG = 4
WINDOW, STRIDE = 110, 90
PASSAGES_PER_DOC = {"Grundfos": 90, "Atlas Copco": 140, "SKF": 170}
# Qwen3:14b pour les premiers passages ; Qwen2.5-VL:3b (entièrement en VRAM, ~5x plus rapide sur une
# RTX 4060 8 Go) pour la suite. Le modèle utilisé est enregistré pour chaque passage.
MODEL = os.getenv("RERANK_QGEN_MODEL", "qwen2.5vl:3b")

NOISE_RE = re.compile(r"\.indd\b|^\s*\d+\s*$|^\s*\d+:\d+\s*$|CAM_edition", re.I)
STOP = set("""a an and are as at be by can for from has have how if in into is it its may must not of on or
should that the their then there these this to use used using was what when where which while who why will
with without your you do does after before during each more most other such than they them also only""".split())


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s", "e"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    return t


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z][a-z\-]{2,}", text.lower()) if t not in STOP]


def passages() -> list[dict]:
    """Passages rédigés des trois manuels (provenance : document, page physique)."""
    out = []
    for doc in load_active_documents():
        pages_dir = PROJECT_ROOT / "data" / "processed" / Path(doc["filename"]).stem / "pages"
        for f in sorted(pages_dir.glob("page_*.txt")):
            page = int(f.stem.split("_")[1])
            lines = [ln.strip() for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines()
                     if ln.strip() and not NOISE_RE.search(ln)]
            words = " ".join(lines).split()
            for i in range(0, max(1, len(words) - 40), STRIDE):
                chunk = words[i:i + WINDOW]
                if len(chunk) < 60:
                    continue
                alpha = sum(w.isalpha() and len(w) > 2 for w in chunk) / len(chunk)
                if alpha < 0.6:                         # tableaux de références, listes de cotes
                    continue
                out.append({"pid": f"{doc['document_id']}#p{page}#w{i}", "doc_id": doc["document_id"],
                            "manufacturer": doc["manufacturer"], "pdf": doc["filename"], "page": page,
                            "text": " ".join(chunk)})
    return out


def split_of(doc_id: str, page: int) -> str:
    h = int(hashlib.sha256(f"{doc_id}:{page}".encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


QUESTION_SCHEMA = {"type": "object", "properties": {"questions": {
    "type": "array", "minItems": 3, "maxItems": 3,
    "items": {"type": "object", "properties": {"question": {"type": "string"}, "english": {"type": "string"}},
              "required": ["question", "english"]}}}, "required": ["questions"]}
PROMPT = ("You write search questions for an industrial maintenance assistant.\n"
          "Passage from the {manufacturer} manual (page {page}):\n\"\"\"{text}\"\"\"\n\n"
          "Write exactly 3 short questions that a maintenance technician could ask and that THIS passage answers "
          "precisely: the first two in French, the third in English. Use the technical terms of the passage. "
          "Do not mention page numbers. Keep each question under 20 words. For each question also give its "
          "English translation in \"english\". "
          "Answer in JSON.")


def generate_questions(p: dict, timeout: int = 180) -> list[dict]:
    r = requests.post(f"{OLLAMA_BASE_URL}/api/chat", timeout=timeout, json={
        "model": MODEL, "stream": False, "think": False, "format": QUESTION_SCHEMA, "keep_alive": "10m",
        "options": {"temperature": 0.3, "num_predict": 360, "num_ctx": 2048, "seed": SEED},
        "messages": [{"role": "user", "content": PROMPT.format(**p)}]})
    r.raise_for_status()
    try:
        qs = json.loads(r.json()["message"]["content"]).get("questions", [])
    except json.JSONDecodeError:                      # sortie tronquée : passage ignoré (compté)
        return []
    return [{"question": q["question"].strip(), "english": q["english"].strip()} for q in qs
            if isinstance(q, dict) and 10 <= len(q.get("question", "").strip()) <= 220][:3]


def verified(english: str, passage: str) -> bool:
    """Au moins deux termes techniques de la question (version anglaise) présents dans le passage."""
    return len(set(_tokens(english)) & set(_tokens(passage))) >= 2


def _models_used() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in QUESTIONS_CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            m = json.loads(line).get("model", "qwen3:14b")
            out[m] = out.get(m, 0) + 1
    return out


def _load_cache() -> dict[str, list[str]]:
    if not QUESTIONS_CACHE.is_file():
        return {}
    rows = [json.loads(line) for line in QUESTIONS_CACHE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["pid"]: r["questions"] for r in rows}


def build(progress=print) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool = passages()
    progress(f"{len(pool)} passages rédigés dans les 3 manuels")
    chosen = []
    for man, n in PASSAGES_PER_DOC.items():
        cands = [p for p in pool if p["manufacturer"] == man]
        rng.shuffle(cands)
        chosen += cands[:n]
    cache = _load_cache()
    t0 = time.perf_counter()
    with QUESTIONS_CACHE.open("a", encoding="utf-8") as fh:
        for n, p in enumerate(chosen):
            if p["pid"] in cache:
                continue
            try:
                cache[p["pid"]] = generate_questions(p)
            except Exception as exc:                      # Ollama momentanément indisponible : on continue
                progress(f"  question non générée ({p['pid']}): {exc.__class__.__name__}")
                continue
            fh.write(json.dumps({"pid": p["pid"], "questions": cache[p["pid"]], "model": MODEL},
                                ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0:
                progress(f"  {n + 1}/{len(chosen)} passages — {time.perf_counter() - t0:.0f} s")

    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
    matrix = vec.fit_transform([p["text"] for p in pool])
    index = {p["pid"]: i for i, p in enumerate(pool)}
    examples, rejected = [], 0
    for p in chosen:
        pi = index[p["pid"]]
        for item in cache.get(p["pid"], []):
            q, q_en = item["question"], item["english"]
            if not verified(q_en, p["text"]):
                rejected += 1
                continue
            qv = vec.transform([q_en])
            sims = linear_kernel(qv, matrix).ravel()
            pos_sim = linear_kernel(matrix[pi], matrix).ravel()
            negs = []
            for j in sims.argsort()[::-1]:
                c = pool[j]
                if c["doc_id"] == p["doc_id"] and abs(c["page"] - p["page"]) <= 1:
                    continue
                if pos_sim[j] > 0.8:                      # quasi-doublon du positif (texte répété)
                    continue
                negs.append(c)
                if len(negs) == N_NEG:
                    break
            examples.append({
                "query": q, "query_en": q_en, "positive": p["text"], "positive_id": p["pid"],
                "negatives": [c["text"] for c in negs], "negative_ids": [c["pid"] for c in negs],
                "doc_id": p["doc_id"], "manufacturer": p["manufacturer"], "page": p["page"],
                "split": split_of(p["doc_id"], p["page"]),
                "verification": "auto: question générée par Qwen3 depuis le passage, >= 2 termes techniques "
                                "communs; négatifs TF-IDF d'autres pages"})
    with DATASET_FILE.open("w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    stats = {
        "examples": len(examples), "rejected_unverified": rejected, "passages_used": len(chosen),
        "splits": {s: sum(e["split"] == s for e in examples) for s in ("train", "val", "test")},
        "by_manufacturer": {m: sum(e["manufacturer"] == m for e in examples) for m in PASSAGES_PER_DOC},
        "negatives_per_example": N_NEG, "seed": SEED, "question_models": _models_used(),
        "sha256": hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest(),
    }
    STATS_FILE.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(f"Jeu d'adaptation (manuels réels) : {stats}")
    return stats


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if split is None or r["split"] == split]


if __name__ == "__main__":
    if "stats" in sys.argv:
        print(STATS_FILE.read_text(encoding="utf-8"))
    else:
        build()
