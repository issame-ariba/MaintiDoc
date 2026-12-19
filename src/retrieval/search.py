"""
Étape 4 — Recherche multimodale par similarité cosinus.

La requête est soit un texte, soit une image : elle est encodée par CLIP dans
le même espace que les éléments indexés, puis comparée par similarité cosinus.

Problème connu : une requête texte obtient des similarités bien plus élevées
avec des textes (~0.6-0.9) qu'avec des images (~0.2-0.3). Un classement unique
ferait disparaître les images. En mode "tous", on interroge donc chaque
modalité séparément puis on fusionne (k_texte + k_tableau + k_image).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from PIL import Image

from src.corpus import active_corpus_document_ids
from src.embeddings.clip_embedder import get_embedder
from src.utils.paths import resolve_project_path
from src.vectorstore.stores import get_store

TypeResultat = Literal["tous", "texte", "image", "tableau"]

TYPES = {
    "texte": ["texte"],
    "tableau": ["tableau"],
    "image": ["image", "description_image"],
}


def resolve(path: str | None) -> Path | None:
    return resolve_project_path(path)


def _merge_images(results: list[dict]) -> list[dict]:
    """Une figure peut sortir via son embedding visuel ET via sa description :
    on ne garde qu'un résultat par image (meilleure similarité)."""
    merged: dict[str, dict] = {}
    others = []
    for r in results:
        meta = r["metadata"]
        if meta["type"] in ("image", "description_image"):
            key = meta["image"]
            best = merged.get(key)
            if best is None or r["similarity"] > best["similarity"]:
                merged[key] = {**r, "match": meta["type"]}
        else:
            others.append(r)
    return others + list(merged.values())


def rechercher(
    texte: str | None = None,
    image: str | Path | Image.Image | None = None,
    type_resultat: TypeResultat = "tous",
    k: int = 5,
    k_images: int = 2,
    backend: str | None = None,
    corpus_document_ids: list[str] | None = None,
) -> list[dict]:
    """
    Rechercher les k éléments les plus proches d'une requête texte OU image.

    Retourne une liste triée de dicts :
        {"id", "type", "page", "pdf", "similarity", "document",
         "image" (chemin absolu ou None), "description", "metadata"}
    """
    if (texte is None) == (image is None):
        raise ValueError("Fournissez soit un texte, soit une image.")
    if type_resultat not in ("tous", *TYPES):
        raise ValueError("type_resultat : 'tous', 'texte', 'image' ou 'tableau'.")
    k = max(1, int(k))
    active_ids = active_corpus_document_ids() if corpus_document_ids is None else corpus_document_ids
    if not active_ids:
        return []

    embedder, store = get_embedder(), get_store(backend)
    vector = embedder.encode_text(texte) if texte is not None else embedder.encode_image(image)

    if type_resultat == "tous":
        raw = (
            store.query(vector, k=k, types=TYPES["texte"], corpus_document_ids=active_ids)
            + store.query(vector, k=max(1, k // 3), types=TYPES["tableau"],
                          corpus_document_ids=active_ids)
            + store.query(vector, k=k_images * 3, types=TYPES["image"],
                          corpus_document_ids=active_ids)
        )
        raw = _merge_images(raw)
        images = sorted([r for r in raw if r["metadata"]["type"] in TYPES["image"]],
                        key=lambda r: -r["similarity"])[:k_images]
        raw = [r for r in raw if r["metadata"]["type"] not in TYPES["image"]] + images
    else:
        raw = store.query(vector, k=k * 3 if type_resultat == "image" else k,
                          types=TYPES[type_resultat], corpus_document_ids=active_ids)
        raw = _merge_images(raw)[:k] if type_resultat == "image" else raw

    results = []
    for r in sorted(raw, key=lambda r: -r["similarity"]):
        meta = r["metadata"]
        kind = "image" if meta["type"] in TYPES["image"] else meta["type"]
        results.append({
            "id": r["id"],
            "type": kind,
            "match": r.get("match", meta["type"]),
            "page": meta.get("page", -1),
            "pdf": meta.get("pdf", "?"),
            "similarity": round(float(r["similarity"]), 4),
            "document": r["document"],
            "image": str(resolve(meta.get("image"))) if meta.get("image") else None,
            "description": meta.get("description", ""),
            "metadata": meta,
        })
    return results


def afficher_resultats(results: list[dict], max_side: int = 500) -> None:
    """Afficher les résultats dans un notebook (texte ou aperçu d'image)."""
    from IPython.display import display

    for rank, r in enumerate(results, start=1):
        print(f"\n{rank}. {r['type'].upper()} | {r['pdf']} | page {r['page']} "
              f"| similarité cosinus = {r['similarity']:.3f}"
              + (f" | via {r['match']}" if r["type"] == "image" else ""))
        if r["image"] and Path(r["image"]).is_file():
            with Image.open(r["image"]) as img:
                preview = img.convert("RGB")
                preview.thumbnail((max_side, max_side))
                display(preview)
            if r["description"]:
                print("Description VLM :", r["description"][:400], "…")
        else:
            print(r["document"])
