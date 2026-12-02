"""
Étape 5 — Le retriever multimodal transformé en outils agentiques (BODY).

Le nom, la description (docstring) et le schéma des arguments de chaque outil
sont envoyés au LLM : c'est ce qui lui permet de décider QUAND et COMMENT
appeler l'outil. Les sorties sont du JSON compact, sans chemins absolus.

Outils :
    retriever_tool        recherche par requête texte (texte / tableaux / figures)
    image_retriever_tool  recherche par image (CLIP image -> index)
    analyser_image_tool   lecture d'une image utilisateur par le VLM
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from src.config import DATA_DIR, PROJECT_ROOT
from src.indexing.indexer import rel
from src.retrieval.search import rechercher

MAX_CHARS_DESCRIPTION = 700


def _format_results(results: list[dict]) -> str:
    """Résultats -> JSON destiné au LLM (références S1, S2… locales à l'appel)."""
    sources = []
    for n, r in enumerate(results, start=1):
        item = {
            "ref": f"S{n}",
            "type": r["type"],
            "pdf": r["pdf"],
            "page": r["page"],
            "similarite": r["similarity"],
        }
        if r["type"] == "image":
            item["image"] = rel(r["image"]) if r["image"] else None
            item["description_vlm"] = (r["description"] or "(pas de description)")[:MAX_CHARS_DESCRIPTION]
        else:
            item["contenu"] = r["document"]
            if r["type"] == "tableau" and r["image"]:
                item["image"] = rel(r["image"])
        sources.append(item)
    if not sources:
        return json.dumps({"sources": [], "note": "Aucun résultat : la base est peut-être vide."})
    return json.dumps({"sources": sources}, ensure_ascii=False)


def _safe_image_path(chemin_image: str) -> Path:
    """N'autoriser que des images situées dans le dossier data/ du projet."""
    path = Path(chemin_image)
    path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    if not path.is_relative_to(DATA_DIR.resolve()):
        raise ValueError("Chemin d'image non autorisé (doit être dans data/).")
    if not path.is_file():
        raise FileNotFoundError(f"Image introuvable : {chemin_image}")
    return path


@tool
def retriever_tool(
    requete: str,
    type_resultat: Literal["tous", "texte", "image", "tableau"] = "tous",
    k: int = 6,
) -> str:
    """Rechercher dans les documents PDF indexés (texte, tableaux et figures).

    À utiliser pour TOUTE question sur le contenu des documents : définitions,
    explications, chiffres, hyperparamètres, résultats, figures ou schémas.

    Args:
        requete: requête de recherche courte et précise, RÉDIGÉE EN ANGLAIS
            (le modèle d'embedding CLIP est anglophone), ex. "multi-head attention
            linear projections" plutôt que la question complète.
        type_resultat: "texte" pour des passages, "tableau" pour des valeurs
            chiffrées (scores BLEU, hyperparamètres), "image" pour des figures
            ou schémas, "tous" pour une recherche mixte.
        k: nombre de résultats (1 à 10).

    Returns:
        JSON {"sources": [...]} ; chaque source a une référence S1, S2…, une page,
        une similarité cosinus et son contenu (ou la description d'une figure).
    """
    k = max(1, min(int(k), 10))
    return _format_results(rechercher(texte=requete, type_resultat=type_resultat, k=k))


@tool
def image_retriever_tool(chemin_image: str, k: int = 4) -> str:
    """Rechercher dans les documents les éléments visuellement proches d'une image.

    À utiliser quand l'utilisateur fournit une image (chemin dans data/queries/)
    et demande de retrouver la figure correspondante ou les passages associés.
    La recherche se fait dans l'espace commun CLIP (image -> figures et textes).

    Args:
        chemin_image: chemin de l'image fournie par l'utilisateur.
        k: nombre de résultats (1 à 8).
    """
    k = max(1, min(int(k), 8))
    path = _safe_image_path(chemin_image)
    images = rechercher(image=path, type_resultat="image", k=min(k, 3))
    textes = rechercher(image=path, type_resultat="texte", k=k)
    return _format_results(images + textes)


@tool
def analyser_image_tool(chemin_image: str, question: str = "") -> str:
    """Décrire le contenu visible d'une image fournie par l'utilisateur avec un
    modèle vision-langage (Qwen2.5-VL).

    À utiliser pour COMPRENDRE une image jointe (type de schéma, textes lisibles,
    composants) avant de formuler une recherche textuelle dans les documents.
    Ne fournit aucune information issue des documents.

    Args:
        chemin_image: chemin de l'image fournie par l'utilisateur.
        question: ce que l'on cherche à savoir sur l'image.
    """
    from src.multimodal.image_describer import analyse_query_image

    path = _safe_image_path(chemin_image)
    return json.dumps({"analyse_vlm": analyse_query_image(path, question)}, ensure_ascii=False)


TOOLS = [retriever_tool, image_retriever_tool, analyser_image_tool]
