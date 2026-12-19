"""
Correction des numéros de page des fragments TEXTE (sans réindexation).

Bug d'origine (src/ingestion/extract_pdf.py, corrigé) : le texte LlamaIndex
était rangé par « page_label » imprimé au lieu du numéro de page physique.
Pour le manuel SKF (étiquettes décalées : la page physique 78 porte « 74 »),
le texte de la page physique q était enregistré sous la page « q - 4 », alors
que tableaux et images portaient le bon numéro physique.

Ce script :
  1. associe chaque fichier pages/page_NNN.txt à la page physique du PDF dont
     le texte lui correspond le mieux (recouvrement lexical, PyMuPDF) ;
  2. sauvegarde les anciennes valeurs (backups/page_fix_<doc>.json) ;
  3. met à jour page / metadata.page / metadata.source des fragments « texte »
     concernés dans PGVector (embeddings inchangés) et ajoute
     metadata.page_label (numéro imprimé) ;
  4. réécrit pages/ avec le texte correctement aligné (ancien dossier conservé
     sous pages_label_based/).

Idempotent : les fragments déjà corrigés portent metadata.page_fix.

Usage : python -m scripts.fix_page_numbers [--apply]
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import COLLECTION_NAME, PROCESSED_DIR  # noqa: E402
from src.corpus import corpus_pdf_path, load_active_documents  # noqa: E402
from src.database.connection import get_connection  # noqa: E402

FIX_TAG = "2026-12-19 page physique (au lieu de page_label)"
_WORD = re.compile(r"[a-z]{4,}")


def _words(text: str) -> set[str]:
    return set(_WORD.findall((text or "").lower()))


def page_mapping(pdf_path: Path, pages_dir: Path) -> dict[int, int]:
    """Page enregistrée -> page physique réelle (seulement si l'écart est certain)."""
    with pymupdf.open(pdf_path) as pdf:
        physical = [_words(pdf[i].get_text()) for i in range(pdf.page_count)]
    mapping = {}
    for p in range(1, len(physical) + 1):
        f = pages_dir / f"page_{p:03d}.txt"
        if not f.is_file():
            continue
        words = _words(f.read_text(encoding="utf-8"))
        if len(words) < 20:
            continue
        scores = [len(words & ph) / len(words) for ph in physical]
        best = max(range(len(scores)), key=scores.__getitem__)
        if best + 1 != p and scores[best] >= 0.4 and scores[best] > scores[p - 1] + 0.1:
            mapping[p] = best + 1
    return mapping


def labels(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as pdf:
        return [pdf[i].get_label() or str(i + 1) for i in range(pdf.page_count)]


def main(apply: bool) -> None:
    from psycopg import sql

    tbl = sql.Identifier(COLLECTION_NAME)
    for doc in load_active_documents():
        pdf_path = corpus_pdf_path(doc)
        stem = Path(doc["filename"]).stem
        pages_dir = PROCESSED_DIR / stem / "pages"
        with pymupdf.open(pdf_path) as pdf:
            has_labels = any(pdf[i].get_label() for i in range(pdf.page_count))
        # Sans étiquettes imprimées, LlamaIndex numérote déjà physiquement : rien à corriger.
        mapping = page_mapping(pdf_path, pages_dir) if has_labels else {}
        print(f"{doc['manufacturer']:12s} {len(mapping):4d} pages à réaligner")
        if not mapping or not apply:
            continue
        page_labels = labels(pdf_path)
        with get_connection() as conn:
            rows = conn.execute(
                sql.SQL("SELECT id, page, metadata FROM {t} WHERE metadata->>'corpus_document_id' = %s "
                        "AND type = 'texte' AND NOT (metadata ? 'page_fix')").format(t=tbl),
                (doc["document_id"],)).fetchall()
            backup = ROOT / "backups" / f"page_fix_{stem}.json"
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                backup.write_text(json.dumps([{"id": r[0], "page": r[1]} for r in rows]), encoding="utf-8")
            updates = []
            for rid, page, meta in rows:
                new_page = mapping.get(page, page)
                meta = {**meta, "page": new_page, "page_label": page_labels[new_page - 1],
                        "source": f"data/processed/{stem}/pages/page_{new_page:03d}.txt", "page_fix": FIX_TAG}
                updates.append((new_page, json.dumps(meta, ensure_ascii=False), rid))
            with conn.cursor() as cur:
                cur.executemany(sql.SQL("UPDATE {t} SET page = %s, metadata = %s::jsonb WHERE id = %s").format(t=tbl),
                                updates)
            conn.commit()
        print(f"   {len(updates)} fragments texte mis à jour (sauvegarde : {backup.name})")

        # Réécriture des fichiers de pages (ancien dossier conservé)
        legacy = pages_dir.parent / "pages_label_based"
        if not legacy.exists():
            shutil.copytree(pages_dir, legacy)
        moved: dict[int, list[str]] = {}
        for p, q in mapping.items():
            moved.setdefault(q, []).append((legacy / f"page_{p:03d}.txt").read_text(encoding="utf-8"))
        with pymupdf.open(pdf_path) as pdf:
            for q in range(1, pdf.page_count + 1):
                old = legacy / f"page_{q:03d}.txt"
                text = ("\n".join(moved.get(q, [])).strip()                       # texte réaligné
                        or pdf[q - 1].get_text("text", sort=True).strip()          # couche texte du PDF
                        or (old.read_text(encoding="utf-8") if old.is_file() else ""))  # OCR existant
                (pages_dir / f"page_{q:03d}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(apply="--apply" in sys.argv)
