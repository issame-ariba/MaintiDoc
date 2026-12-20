"""
Décrire avec Qwen2.5-VL les figures du corpus actif qui n'ont pas encore de description
indexée, et ajouter les lignes « description_image » dans PGVector (ajout uniquement :
aucune autre ligne n'est modifiée ou supprimée, pas de réindexation).

Usage :
    python -m scripts.describe_missing_figures --manufacturer Grundfos [--limit 20] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.config import COLLECTION_NAME, PROJECT_ROOT
from src.corpus import load_active_documents


def missing_figures(store, manufacturer: str | None) -> list[tuple[str, dict]]:
    sql = (f"SELECT document_id, metadata FROM {COLLECTION_NAME} i WHERE type='image' AND NOT EXISTS ("
           f"SELECT 1 FROM {COLLECTION_NAME} d WHERE d.type='description_image' "
           f"AND d.metadata->>'image' = i.metadata->>'image') ORDER BY metadata->>'image'")
    rows = store._run(lambda c: c.execute(sql).fetchall())
    seen, out = set(), []
    for doc_id, meta in rows:
        if manufacturer and meta.get("manufacturer") != manufacturer:
            continue
        if meta.get("image") in seen:
            continue
        seen.add(meta.get("image"))
        out.append((doc_id, meta))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manufacturer", default=None)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from src.embeddings.clip_embedder import get_embedder
    from src.multimodal.image_describer import describe_image
    from src.utils.paths import existing_project_file
    from src.vectorstore.stores import get_store

    store = get_store()
    todo = missing_figures(store, args.manufacturer)[: args.limit]
    print(f"{len(todo)} figure(s) sans description" + (f" ({args.manufacturer})" if args.manufacturer else ""))
    if args.dry_run or not todo:
        return
    active = {d["filename"]: d for d in load_active_documents()}
    emb = get_embedder()
    added = 0
    for doc_id, meta in todo:
        path = existing_project_file(meta.get("image"))
        if path is None or meta.get("pdf") not in active:
            continue
        stem = Path(meta["pdf"]).stem
        page_file = PROJECT_ROOT / "data" / "processed" / stem / "pages" / f"page_{int(meta['page']):03d}.txt"
        ctx = page_file.read_text(encoding="utf-8")[:1400] if page_file.is_file() else ""
        t0 = time.perf_counter()
        try:
            desc = describe_image(path, meta.get("caption", ""), meta.get("position", ""), page_context=ctx)
        except Exception as exc:
            print(f"  ⚠️ {path.name} : {exc}")
            continue
        if meta.get("caption"):
            desc = f"CAPTION: {meta['caption']}\n{desc}".strip()
        chunks = emb.chunk_text(desc)
        ids = [f"{doc_id}:desc:{path.name}:{i}" for i in range(len(chunks))]
        metas = [{**meta, "type": "description_image", "description": desc, "fragment": i,
                  "description_model": "qwen2.5vl:3b"} for i in range(len(chunks))]
        store.upsert(ids, emb.encode_texts(chunks), chunks, metas)
        added += 1
        print(f"  {path.name} p.{meta['page']} : {len(chunks)} fragment(s), {time.perf_counter() - t0:.1f} s — "
              f"{desc[:90].replace(chr(10), ' ')}…")
    print(json.dumps({"figures_decrites": added}, ensure_ascii=False))


if __name__ == "__main__":
    main()
