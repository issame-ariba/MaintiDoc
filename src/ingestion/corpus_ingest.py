"""
Pipeline d'ingestion du corpus documentaire depuis le manifeste vérifié.

Pour chaque document répertorié dans data/pdf/metadata/documents_manifest.json :
    1. extraction PyMuPDF page par page (texte trié) ;
    2. OCR local (RapidOCR) si la page ne contient pas de couche texte ;
    3. tableaux : PyMuPDF find_tables, texte relu cellule par cellule
       (conserve les espaces), rendu Markdown ;
    4. figures : images intégrées ET schémas vectoriels (regroupement des
       tracés hors tableaux), rendus en PNG, avec la légende « Figure … » ;
    5. découpage en passages (LangChain RecursiveCharacterTextSplitter) ;
    6. métadonnées conservées sur chaque passage : document, titre, famille,
       équipement, type de document, VERSION, PAGE, niveau d'accès et rôles
       autorisés, source, OCR, caractère fictif.

Sorties (aucune donnée source n'est modifiée) :
    data/maintenance_corpus_processed/chunks.jsonl
    data/maintenance_corpus_processed/figures.json
    data/maintenance_corpus_processed/<doc_id>/figures/*.png

Usage : python -m src.ingestion.corpus_ingest
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import pymupdf

from src.config import PROJECT_ROOT
from src.corpus import corpus_pdf_path, load_active_documents
from src.utils.paths import project_path_for_metadata, resolve_project_path

OUT_DIR = PROJECT_ROOT / "data" / "maintenance_corpus_processed"
CHUNKS_FILE = OUT_DIR / "chunks.jsonl"
FIGURES_FILE = OUT_DIR / "figures.json"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_TEXT_CHARS = 40          # en dessous : page considérée comme scannée -> OCR

# Niveau d'accès d'un document -> rôles autorisés à le lire
ACCESS_ROLES = {
    "public": ["lecteur", "technicien", "responsable"],
    "technicien": ["technicien", "responsable"],
    "responsable": ["responsable"],
}


def allowed_roles(access_level: str) -> list[str]:
    return ACCESS_ROLES.get(access_level, ["responsable"])   # inconnu -> le plus restrictif


def load_catalog() -> list[dict]:
    documents = []
    for entry in load_active_documents():
        documents.append({
            **entry,
            "doc_id": entry["document_id"],
            "path": entry["path"],
            "family": entry["equipment_family"],
            "equipment_id": entry.get("model") or "",
            "doc_type": entry["document_type"],
            "version": entry.get("version") or "",
            "access_level": "public",
            "synthetic": False,
        })
    return documents


# ---------------------------------------------------------------------------
# Tableaux
# ---------------------------------------------------------------------------
def _extract_tables(page: pymupdf.Page) -> list[dict]:
    tables = []
    try:
        found = page.find_tables()
    except Exception:
        return tables
    for t in found.tables:
        rows = []
        for row in t.rows:
            cells = []
            for cell in row.cells:
                if cell is None:
                    cells.append("")
                    continue
                txt = page.get_text("text", clip=pymupdf.Rect(cell)).strip()
                cells.append(re.sub(r"\s+", " ", txt))
            if any(cells):
                rows.append(cells)
        if len(rows) < 2:
            continue
        header, body = rows[0], rows[1:]
        md = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
        md += "\n".join("| " + " | ".join(r) + " |" for r in body)
        tables.append({"bbox": tuple(t.bbox), "markdown": md, "rows": len(body), "cols": len(header)})
    return tables


# ---------------------------------------------------------------------------
# Figures (images intégrées + schémas vectoriels)
# ---------------------------------------------------------------------------
def _caption_below(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """Retrouver la légende « Figure … » sous (ou juste au-dessus de) la figure."""
    best, best_dist = "", 1e9
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text = block[:5]
        text = " ".join(text.split())
        if not text.lower().startswith(("figure", "fig.")):
            continue
        dist = abs(y0 - rect.y1) if y0 >= rect.y1 - 5 else abs(rect.y0 - y1) + 50
        if dist < best_dist and dist < 120:
            best, best_dist = text, dist
    return best


def _vector_clusters(page: pymupdf.Page, exclude: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """Regrouper les tracés vectoriels en schémas candidats.

    Un groupe n'est retenu que s'il contient des formes REMPLIES ou des courbes
    (un tableau non détecté n'est fait que de traits) et dépasse 120 x 60 pt.
    """
    rects, rich = [], []
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.is_empty and r.width < 1 and r.height < 1:
            continue
        if any(ex.intersects(r) for ex in exclude):
            continue
        rects.append(r + (-4, -4, 4, 4))
        if d.get("fill") is not None or any(item[0] == "c" for item in d.get("items", [])):
            rich.append(r)
    clusters: list[pymupdf.Rect] = []
    for r in rects:
        merged = True
        cur = pymupdf.Rect(r)
        while merged:
            merged = False
            for c in clusters:
                if c.intersects(cur):
                    cur |= c
                    clusters.remove(c)
                    merged = True
                    break
        clusters.append(cur)
    return [c for c in clusters if c.width > 120 and c.height > 60
            and sum(1 for r in rich if c.contains(r)) >= 2]


def _extract_figures(page: pymupdf.Page, tables: list[dict], fig_dir: Path, doc_id: str) -> list[dict]:
    figures = []
    table_rects = [pymupdf.Rect(t["bbox"]) + (-3, -3, 3, 3) for t in tables]
    candidates: list[tuple[pymupdf.Rect, str]] = []
    for img in page.get_images(full=True):
        for r in page.get_image_rects(img[0]):
            if r.width > 40 and r.height > 40 and r.width < page.rect.width * 0.98:
                candidates.append((r, f"xref{img[0]}"))
    # Une page scannée = une image pleine page : ce n'est pas une figure.
    candidates += [(r, "vector") for r in _vector_clusters(page, table_rects)
                   if not any(r.intersects(c[0]) for c in candidates)]
    for i, (rect, kind) in enumerate(candidates, start=1):
        rect &= page.rect
        out = fig_dir / f"p{page.number + 1:03d}_fig{i}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        page.get_pixmap(clip=rect, dpi=150).save(out)
        figures.append({
            "figure_id": f"{doc_id}:p{page.number + 1}:fig{i}",
            "doc_id": doc_id,
            "page": page.number + 1,
            "kind": kind,
            "bbox": [round(v, 1) for v in rect],
            "path": project_path_for_metadata(out),
            "caption": _caption_below(page, rect),
        })
    return figures


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                          separators=["\n\n", "\n", ". ", " ", ""])


def _ocr_page(page: pymupdf.Page, tmp_dir: Path) -> str:
    from src.ingestion.ocr import ocr_image_file

    tmp_dir.mkdir(parents=True, exist_ok=True)
    img = tmp_dir / f"ocr_p{page.number + 1:03d}.png"
    page.get_pixmap(dpi=200).save(img)
    return ocr_image_file(img)


def ingest_document(entry: dict, splitter=None) -> tuple[list[dict], list[dict], dict]:
    splitter = splitter or _splitter()
    pdf_path = corpus_pdf_path(entry)
    doc_id = entry["doc_id"]
    doc_dir = OUT_DIR / doc_id
    base = {
        key: value
        for key, value in entry.items()
        if value is not None and key not in {"path", "download_url"}
    }
    base.update({
        "doc_id": doc_id,
        "corpus_document_id": entry["document_id"],
        "family": entry["family"],
        "equipment_id": entry.get("equipment_id", ""),
        "doc_type": entry["doc_type"],
        "access_level": entry["access_level"],
        "allowed_roles": allowed_roles(entry["access_level"]),
        "source": entry["path"],
        "pdf": pdf_path.name,
        "synthetic": False,
    })
    chunks, figures = [], []
    stats = {"pages": 0, "ocr_pages": 0, "tables": 0, "figures": 0}
    with pymupdf.open(pdf_path) as pdf:
        stats["sha256"] = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
        for page in pdf:
            stats["pages"] += 1
            pno = page.number + 1
            text = page.get_text("text", sort=True).strip()
            ocr = False
            if len(text) < MIN_TEXT_CHARS:
                text = _ocr_page(page, doc_dir / "ocr").strip()
                ocr = bool(text)
                stats["ocr_pages"] += int(ocr)
            tables = [] if ocr else _extract_tables(page)
            stats["tables"] += len(tables)
            for i, piece in enumerate(splitter.split_text(text)):
                chunks.append({**base, "chunk_id": f"{doc_id}:p{pno}:t{i}", "type": "texte",
                               "page": pno, "ocr": ocr, "text": piece})
            for j, t in enumerate(tables):
                chunks.append({**base, "chunk_id": f"{doc_id}:p{pno}:tab{j}", "type": "tableau",
                               "page": pno, "ocr": False,
                               "text": f"Tableau ({entry['title']}, page {pno}) :\n{t['markdown']}"})
            if not ocr:
                figs = _extract_figures(page, tables, doc_dir / "figures", doc_id)
                for f in figs:
                    f.update({k: v for k, v in base.items()
                              if k not in {"page", "path", "figure_id"}})
                figures += figs
                stats["figures"] += len(figs)
    return chunks, figures, stats


def _figure_description(fig: dict, use_vlm: bool) -> tuple[str, str]:
    """Décrire une figure uniquement avec le VLM local, ou conserver sa légende."""
    if use_vlm:
        try:
            from src.multimodal.image_describer import describe_image

            page_ctx = fig.get("caption", "")
            image_path = resolve_project_path(fig["path"])
            if image_path is None or not image_path.is_file():
                raise FileNotFoundError(f"Figure extraite introuvable : {fig['path']}")
            return describe_image(image_path, fig.get("caption", ""), "",
                                  page_context=page_ctx), "vlm"
        except Exception as exc:  # VLM indisponible : on n'invente rien
            return "", f"vlm_error: {exc}"
    return "", "none"


def run(describe: bool = True, progress=print) -> dict:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    splitter = _splitter()
    use_vlm = False
    if describe:
        from src.multimodal.image_describer import vlm_status

        use_vlm, msg = vlm_status()
        if not use_vlm:
            progress(f"VLM indisponible ({msg}) : figures décrites par leur légende uniquement.")
    all_chunks, all_figs, report = [], [], {}
    for entry in catalog:
        chunks, figs, stats = ingest_document(entry, splitter)
        for f in figs:
            desc, origin = _figure_description(f, use_vlm)
            f["description"], f["description_origin"] = desc, origin
            text = "\n".join(x for x in (f["caption"], desc) if x)
            if text:
                all_chunks.append({**{k: v for k, v in f.items()
                                      if k not in {"path", "bbox", "kind", "caption", "description",
                                                   "description_origin", "figure_id"}},
                                   "doc_type": entry["doc_type"], "synthetic": entry.get("synthetic", False),
                                   "chunk_id": f"{f['figure_id']}:desc", "type": "description_image",
                                   "ocr": False, "image": f["path"], "figure_id": f["figure_id"],
                                   "text": f"Figure ({entry['title']}, page {f['page']}) : {text}"})
        all_chunks += chunks
        all_figs += figs
        report[entry["doc_id"]] = stats
        progress(f"{entry['doc_id']}: {stats}")
    with CHUNKS_FILE.open("w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    FIGURES_FILE.write_text(json.dumps(all_figs, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {
        "documents": len(catalog), "chunks": len(all_chunks), "figures": len(all_figs),
        "ocr_pages": sum(s["ocr_pages"] for s in report.values()),
        "tables": sum(s["tables"] for s in report.values()),
        "duree_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "ingestion_report.json").write_text(
        json.dumps({"summary": summary, "documents": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(f"Ingestion terminée : {summary}")
    return summary


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_figures() -> list[dict]:
    return json.loads(FIGURES_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import sys

    run(describe="--no-vlm" not in sys.argv)
