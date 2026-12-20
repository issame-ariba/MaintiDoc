"""
Outils de l'agent LangGraph MaintiDoc (BODY du cycle ReAct).

Documentation (PGVector, même index que FastAPI et Streamlit) :
    search_manuals_tool       recherche hybride (CLIP + plein texte) dans les 3 manuels
    table_retriever_tool      recherche ciblée dans les tableaux extraits
    figure_search_tool        recherche de figures par texte (CLIP)
    image_retriever_tool      recherche visuelle à partir d'une image jointe (CLIP image -> figures)
    analyser_image_tool       description d'une image jointe par Qwen2.5-VL
    list_documents_tool       inventaire du corpus actif indexé
    get_page_context_tool     texte complet d'une page pour vérifier une citation

Maintenance (serveur MCP réel, identité signée fixée par le backend) :
    get_equipment_history_mcp_tool   historique d'un équipement
    search_interventions_mcp_tool    recherche dans l'historique
    get_open_tickets_mcp_tool        tickets BROUILLON / EN ATTENTE
    prepare_ticket_draft_tool        proposition de ticket au statut BROUILLON
    consulter_garantie_tool          outil LOCAL (base MaintiDoc) : état de garantie (catégorie SAV « Garantie »)

L'identité de l'utilisateur ne figure dans AUCUN argument : elle provient du
contexte authentifié (src.security.permissions.get_auth_context). Aucun outil
ne valide un ticket et aucun ne pilote un équipement.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from src.config import DATA_DIR, PROCESSED_DIR
from src.corpus import load_active_documents
from src.utils.paths import resolve_project_path

MAX_CHARS_SOURCE = 900
MAX_CHARS_PAGE_CONTEXT = 3500
FABRICANTS = {"grundfos": ["pumps"], "atlas copco": ["compressors"], "skf": ["bearings"]}


def _user() -> dict:
    from src.security.permissions import get_auth_context

    return get_auth_context()


def _format_sources(sources: list[dict], kind: str = "doc") -> str:
    out = []
    for n, s in enumerate(sources, start=1):
        item = {"ref": f"S{n}", "type": "image" if kind == "image" else s.get("type", "texte"),
                "pdf": s.get("pdf"), "manufacturer": s.get("manufacturer"), "page": s.get("page"),
                "similarite": round(float(s.get("score") or 0), 4)}
        if kind == "image":
            item["image"] = s.get("image")
            item["description_vlm"] = (s.get("caption") or "(pas de description)")[:600]
        else:
            item["contenu"] = (s.get("text") or s.get("excerpt") or "")[:MAX_CHARS_SOURCE]
            if s.get("image"):
                item["image"] = s["image"]
        out.append(item)
    if not out:
        return json.dumps({"sources": [], "note": "Aucun résultat dans le corpus actif."}, ensure_ascii=False)
    return json.dumps({"sources": out}, ensure_ascii=False)


def _families(fabricant: str) -> list[str] | None:
    return FABRICANTS.get((fabricant or "").strip().lower())


def _safe_image_path(chemin_image: str) -> Path:
    """N'autoriser que des images situées dans le dossier data/ du projet."""
    path = resolve_project_path(chemin_image)
    if path is None:
        raise ValueError("Chemin d'image non résolvable.")
    path = path.resolve()
    if not path.is_relative_to(DATA_DIR.resolve()):
        raise ValueError("Chemin d'image non autorisé (doit être dans data/).")
    if not path.is_file():
        raise FileNotFoundError(f"Image introuvable : {chemin_image}")
    return path


# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------
@tool
def search_manuals_tool(requete: str, fabricant: Literal["", "Grundfos", "Atlas Copco", "SKF"] = "",
                        k: int = 6) -> str:
    """Rechercher des passages dans les manuels (procédures, maintenance, dépannage, explications).

    Args:
        requete: requête courte en ANGLAIS (les manuels sont en anglais),
            ex. "preventive maintenance checks regular intervals".
        fabricant: "Grundfos" (pompes CR), "Atlas Copco" (air comprimé), "SKF" (roulements) ou "" (auto).
        k: nombre de passages (3 à 8).
    """
    from src.retrieval import hybrid

    k = max(3, min(int(k), 8))
    res = hybrid.search(requete, _user()["role"], k=k, families=_families(fabricant),
                        types=["texte", "description_image"])
    return _format_sources(res.sources)


@tool
def table_retriever_tool(requete: str, fabricant: Literal["", "Grundfos", "Atlas Copco", "SKF"] = "",
                         k: int = 4) -> str:
    """Rechercher dans les tableaux extraits (valeurs, couples de serrage, intervalles, dimensions).

    Args:
        requete: requête courte en anglais, ex. "grease relubrication interval" ou "tightening torque".
        fabricant: "Grundfos", "Atlas Copco", "SKF" ou "" (auto).
        k: nombre de tableaux (2 à 6).
    """
    from src.retrieval import hybrid

    k = max(2, min(int(k), 6))
    res = hybrid.search(requete, _user()["role"], k=k, families=_families(fabricant), types=["tableau"])
    return _format_sources(res.sources)


@tool
def figure_search_tool(requete: str, fabricant: Literal["", "Grundfos", "Atlas Copco", "SKF"] = "",
                       k: int = 3) -> str:
    """Retrouver des figures/schémas (coupe de pompe, schéma de compresseur, montage de roulement).

    Args:
        requete: description courte en anglais, ex. "pump sectional drawing" ou "induction heater bearing".
        fabricant: "Grundfos", "Atlas Copco", "SKF" ou "" (auto).
        k: nombre de figures (1 à 6).
    """
    from src.retrieval import hybrid

    hits = hybrid.image_search(_user()["role"], query=requete, k=max(1, min(int(k), 6)),
                               families=_families(fabricant))
    return _format_sources(hits, kind="image")


@tool
def image_retriever_tool(chemin_image: str, k: int = 4) -> str:
    """Rechercher dans les manuels les figures visuellement proches d'une image jointe (CLIP).

    Args:
        chemin_image: chemin de l'image fournie par l'utilisateur (dans data/).
        k: nombre de figures (1 à 6).
    """
    from src.retrieval import hybrid

    path = _safe_image_path(chemin_image)
    hits = hybrid.image_search(_user()["role"], image_path=path, k=max(1, min(int(k), 6)), families=[])
    return _format_sources(hits, kind="image")


@tool
def analyser_image_tool(chemin_image: str, question: str = "") -> str:
    """Décrire le contenu visible d'une image jointe avec Qwen2.5-VL (VLM local).

    Args:
        chemin_image: chemin de l'image fournie par l'utilisateur.
        question: question précise sur le contenu visuel.
    """
    from src.multimodal.image_describer import analyse_query_image

    path = _safe_image_path(chemin_image)
    return json.dumps({"analyse_vlm": analyse_query_image(path, question)}, ensure_ascii=False)


@tool
def list_documents_tool() -> str:
    """Lister les manuels du corpus actif et le nombre de fragments indexés dans PGVector."""
    from src.retrieval import hybrid

    return json.dumps(hybrid.index_stats(), ensure_ascii=False)


@tool
def get_page_context_tool(pdf_name: str, page: int, window: int = 0) -> str:
    """Lire le texte complet d'une page d'un manuel pour vérifier le contexte exact d'une citation.

    Args:
        pdf_name: nom du PDF (champ "pdf" d'une source).
        page: numéro de page (>= 1).
        window: pages voisines à inclure (0 ou 1).
    """
    window = max(0, min(int(window), 1))
    page = max(1, int(page))
    if pdf_name not in {d["filename"] for d in load_active_documents()}:
        return json.dumps({"erreur": f"Document absent du corpus actif : {pdf_name}"}, ensure_ascii=False)
    pages_dir = PROCESSED_DIR / Path(pdf_name).stem / "pages"
    content = []
    for p in range(max(1, page - window), page + window + 1):
        f = pages_dir / f"page_{p:03d}.txt"
        if f.is_file():
            content.append({"page": p, "texte": f.read_text(encoding="utf-8")[:MAX_CHARS_PAGE_CONTEXT]})
    if not content:
        return json.dumps({"erreur": f"Page {page} introuvable dans {pdf_name}."}, ensure_ascii=False)
    return json.dumps({"pdf": pdf_name, "pages": content}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Maintenance via le serveur MCP
# ---------------------------------------------------------------------------
def _mcp(fn_name: str, *args, **kwargs) -> str:
    from src.mcp import client

    try:
        user = _user()
    except Exception as exc:
        return json.dumps({"status": "error", "code": "unauthenticated", "message": str(exc)}, ensure_ascii=False)
    res = client.safe_call(getattr(client, fn_name), user, *args, **kwargs)
    return json.dumps({**res, "via": "MCP"}, ensure_ascii=False, default=str)


@tool
def get_equipment_history_mcp_tool(equipment_id: str) -> str:
    """Historique des interventions d'un équipement (serveur MCP ; ex. "PMP-101", "CMP-204", "BRG-301")."""
    return _mcp("get_equipment_history", equipment_id)


@tool
def search_interventions_mcp_tool(query: str, equipment_id: str = "") -> str:
    """Rechercher dans l'historique des interventions par mots-clés français (serveur MCP).

    Args:
        query: mots-clés, ex. "fuite garniture" ou "filtre colmaté".
        equipment_id: identifiant d'équipement optionnel.
    """
    return _mcp("search_interventions", query, equipment_id)


@tool
def get_open_tickets_mcp_tool(equipment_id: str = "") -> str:
    """Tickets BROUILLON / EN ATTENTE DE VALIDATION (serveur MCP), pour éviter les doublons."""
    return _mcp("get_open_tickets", equipment_id)


@tool
def prepare_ticket_draft_tool(equipment_id: str, title: str, description: str, symptoms: str = "",
                              diagnosis: str = "", probable_cause: str = "", recommended_action: str = "",
                              priority: Literal["basse", "moyenne", "haute", "critique"] = "moyenne") -> str:
    """Préparer une PROPOSITION de ticket d'intervention au statut BROUILLON (serveur MCP).

    Le ticket n'est jamais validé par l'IA : l'utilisateur le vérifie et le soumet,
    puis un responsable humain le valide ou le refuse. N'utilise cet outil que si
    l'utilisateur demande explicitement un ticket et a donné l'identifiant de l'équipement.

    Args:
        equipment_id: identifiant de l'équipement (ex. "PMP-101").
        title: titre court de l'anomalie.
        description: description du problème signalé.
        symptoms: symptômes observés.
        diagnosis: diagnostic proposé, fondé sur les manuels (cite document et page).
        probable_cause: cause possible.
        recommended_action: action recommandée (inspection, remplacement… jamais une commande machine).
        priority: basse | moyenne | haute | critique.
    """
    return _mcp("create_ticket_draft", equipment_id, title, description, symptoms=symptoms, diagnosis=diagnosis,
                probable_cause=probable_cause, recommended_action=recommended_action, priority=priority)


@tool
def consulter_garantie_tool(equipment_id: str) -> str:
    """Consulter l'état de GARANTIE d'un équipement (outil local, catégorie SAV « Garantie »).

    À utiliser pour les questions de garantie / SAV / prise en charge fournisseur, pas pour la
    documentation technique. Données de démonstration fictives.

    Args:
        equipment_id: identifiant de l'équipement (ex. "PMP-101").
    """
    from src.maintenance.warranty import consulter_garantie

    try:
        return json.dumps(consulter_garantie(_user(), equipment_id), ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False)


TOOLS = [
    search_manuals_tool,
    table_retriever_tool,
    figure_search_tool,
    image_retriever_tool,
    analyser_image_tool,
    list_documents_tool,
    get_page_context_tool,
    get_equipment_history_mcp_tool,
    search_interventions_mcp_tool,
    consulter_garantie_tool,
    get_open_tickets_mcp_tool,
    prepare_ticket_draft_tool,
]
