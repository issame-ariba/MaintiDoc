"""
Audit des numéros de page : index PGVector, passages Qdrant et fichiers de page, comparés aux PDF.

Pour chaque fragment de texte, le contenu est recherché dans TOUTES les pages physiques du PDF ; la page
enregistrée doit être la meilleure (comparaison par 5-grammes de caractères, insensible aux espaces et aux
mots collés). Tableaux et images : le numéro du fichier extrait doit être celui de la page enregistrée.

Réparation (--apply), sans recalcul d'embedding PGVector et après sauvegarde dans backups/ :
  1. fragments de texte restés sur l'étiquette imprimée (l'identifiant « …:texte:75:0 » garde l'étiquette 75 ;
     la page physique correspondante du manuel SKF est la 79). scripts/fix_page_numbers.py ne déplaçait que les
     pages reconnues par recouvrement de mots et laissait les autres ;
  2. fichiers de page contenant le texte d'une autre page (pages sans couche texte) : OCR local, sinon vide ;
  3. passages Qdrant issus de ces fichiers : remplacés.

Usage : python -m scripts.audit_pages [--apply]        (rapport : reports/PAGE_AUDIT.md)
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

from src.config import COLLECTION_NAME, PROCESSED_DIR, PROJECT_ROOT
from src.corpus import corpus_pdf_path, load_active_documents
from src.database.connection import get_connection

GAP = 0.1                    # écart minimal pour déclarer qu'une autre page convient mieux
MIN_BEST = 0.5               # en dessous, le fragment n'est reconnaissable nulle part (repères d'imprimerie…)
OCR_LAYER = 0.5              # couche texte de la page < moitié du fragment : texte issu de l'OCR, non vérifiable
FIX_TAG = "2026-12-21 page physique d'après l'étiquette et le contenu"


def grams(text: str, n: int = 5) -> set[str]:
    s = re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", (text or "").lower()))
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def best_page(text: str, pages: list[set[str]], stored: int) -> tuple[int, float, float]:
    """(meilleure page, recouvrement sur cette page, recouvrement sur la page enregistrée)."""
    g = grams(text)
    if not g:
        return stored, 0.0, 0.0
    cov = [len(g & p) / len(g) for p in pages]
    top = max(cov)
    own = cov[stored - 1] if 1 <= stored <= len(cov) else 0.0
    return (stored if own >= top - GAP else cov.index(top) + 1), top, own


def audit_document(conn, doc: dict) -> dict:
    with pymupdf.open(corpus_pdf_path(doc)) as pdf:
        pages = [grams(p.get_text()) for p in pdf]
        by_label = {p.get_label(): i for i, p in enumerate(pdf, 1) if p.get_label()}
        labels = [p.get_label() for p in pdf]
    count = {"texte": Counter(), "tableau": Counter(), "figure": Counter(), "fichier": Counter()}
    moves, unknown = [], []
    rows = conn.execute(f"SELECT id, type, page, contenu, metadata FROM {COLLECTION_NAME} "
                        "WHERE metadata->>'corpus_document_id' = %s", (doc["document_id"],)).fetchall()
    for rid, typ, page, text, meta in rows:
        kind = {"texte": "texte", "tableau": "tableau"}.get(typ, "figure")
        if meta.get("page") != page or not 1 <= (page or 0) <= len(pages):
            count[kind]["métadonnée incohérente"] += 1
            continue
        if kind != "texte":
            m = re.search(r"page_(\d+)", meta.get("image") or meta.get("source") or "")
            count[kind]["correct" if m and int(m[1]) == page else "à vérifier"] += 1
            continue
        target, top, own = best_page(text, pages, page)
        if by_label and target != page:                    # confirmer par l'étiquette d'origine, plus fiable
            lp = by_label.get(rid.split(":")[2])
            if lp and lp != page and len(grams(text) & pages[lp - 1]) / max(1, len(grams(text))) >= top - GAP:
                target, top = lp, max(top, MIN_BEST)
        # Page sans couche texte suffisante (image lue par OCR à l'indexation) : le PDF ne permet pas de vérifier
        # le fragment ; un mot isolé retrouvé ailleurs (« MOMENTUM », SKF p. 12) ne prouve pas un décalage.
        ocr_page = len(pages[page - 1]) < OCR_LAYER * len(grams(text))
        if target == page:
            count[kind]["correct"] += 1
        elif top < MIN_BEST or ocr_page:
            count[kind]["non vérifiable"] += 1
            unknown.append((rid, page, (text or "")[:60]))
        else:
            count[kind]["mauvaise page"] += 1
            moves.append((rid, page, target, meta))
    stem = Path(doc["filename"]).stem
    files = []
    for i in range(1, len(pages) + 1):
        f = PROCESSED_DIR / stem / "pages" / f"page_{i:03d}.txt"
        target, top, own = best_page(f.read_text(encoding="utf-8") if f.is_file() else "", pages, i)
        wrong = target != i and top >= .9 and own < .1     # texte entier d'une autre page
        count["fichier"]["mauvaise page" if wrong else "correct"] += 1
        if wrong:
            files.append((i, target))
    return {"doc": doc, "stem": stem, "labels": labels, "count": count, "moves": moves, "unknown": unknown,
            "files": files}


def _ocr_page(doc: dict, page: int) -> str:
    from src.ingestion.ocr import ocr_image_file

    with pymupdf.open(corpus_pdf_path(doc)) as pdf:
        if pdf[page - 1].get_text().strip():
            return pdf[page - 1].get_text("text", sort=True).strip()
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            pdf[page - 1].get_pixmap(dpi=150).save(tmp)
            return (ocr_image_file(tmp) or "").strip()
        except Exception as exc:
            print(f"   OCR impossible p. {page} : {exc.__class__.__name__}")
            return ""
        finally:
            Path(tmp).unlink(missing_ok=True)


def repair(conn, res: dict) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = PROJECT_ROOT / "backups" / f"audit_pages_{res['stem']}_{stamp}.json"
    backup.parent.mkdir(exist_ok=True)
    pages_dir = PROCESSED_DIR / res["stem"] / "pages"
    old_files = {i: (pages_dir / f"page_{i:03d}.txt").read_text(encoding="utf-8") for i, _ in res["files"]}
    backup.write_text(json.dumps({"fragments": [{"id": r, "page": p, "metadata": m} for r, p, _, m in res["moves"]],
                                  "fichiers": old_files}, ensure_ascii=False), encoding="utf-8")
    updates = []
    for rid, _, target, meta in res["moves"]:
        new = {**meta, "page": target, "page_label": res["labels"][target - 1], "page_fix": FIX_TAG,
               "source": f"data/processed/{res['stem']}/pages/page_{target:03d}.txt"}
        updates.append((target, json.dumps(new, ensure_ascii=False), rid))
    with conn.cursor() as cur:
        cur.executemany(f"UPDATE {COLLECTION_NAME} SET page=%s, metadata=%s::jsonb WHERE id=%s", updates)
    conn.commit()
    for i, _ in res["files"]:
        (pages_dir / f"page_{i:03d}.txt").write_text(_ocr_page(res["doc"], i), encoding="utf-8")
    print(f"   {len(updates)} fragments et {len(old_files)} fichiers corrigés (sauvegarde : {backup.name})")
    if old_files:
        from src.vectorstore import qdrant_bge

        if qdrant_bge.available():
            print("   Qdrant :", qdrant_bge.reindex_pages(res["doc"], [i for i, _ in res["files"]]))


def main(apply: bool) -> int:
    lines = ["# Audit des numéros de page", "",
             f"Généré le {time.strftime('%d/%m/%Y %H:%M')} par `python -m scripts.audit_pages`. Chaque fragment de "
             "texte est recherché dans toutes les pages physiques du PDF ; pour un tableau ou une figure, le fichier "
             "extrait doit porter le numéro de la page enregistrée.", "",
             "| Manuel | Élément | Correct | Mauvaise page | Non vérifiable | Autre |", "|---|---|---|---|---|---|"]
    wrong = 0
    with get_connection() as conn:
        for doc in load_active_documents():
            res = audit_document(conn, doc)
            if apply and (res["moves"] or res["files"]):
                repair(conn, res)
                res = audit_document(conn, doc)
            for kind, c in res["count"].items():
                other = {k: v for k, v in c.items() if k not in ("correct", "mauvaise page", "non vérifiable")}
                wrong += c["mauvaise page"] + sum(other.values())
                lines.append(f"| {doc['manufacturer']} | {kind} | {c['correct']} | {c['mauvaise page']} | "
                             f"{c['non vérifiable']} | {other or 0} |")
                print(doc["manufacturer"], kind, dict(c))
            for u in res["unknown"][:5]:
                print("   non vérifiable :", u)
    lines += ["", "« Non vérifiable » : fragments sans contenu reconnaissable dans la couche texte (repères "
              "d'imprimerie hors cadre, pages lues par OCR). Leur page est celle du fichier extrait."]
    (PROJECT_ROOT / "reports" / "PAGE_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrong


if __name__ == "__main__":
    sys.exit(1 if main("--apply" in sys.argv) else 0)
