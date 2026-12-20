"""
Serveur MCP MaintiDoc — historique et préparation des interventions de maintenance.

Implémenté avec FastMCP (SDK MCP officiel, JSON-RPC 2.0). Outils exposés :

    get_equipment_history(equipment_id)          historique des interventions d'un équipement
    search_interventions(query, equipment_id)    recherche plein texte dans l'historique
    get_open_tickets(equipment_id)               tickets BROUILLON / EN ATTENTE DE VALIDATION
    create_ticket_draft(...)                     proposition de ticket au statut BROUILLON
    create_ticket(equipment_id, title, description, approval_token)
                                                 ordre de travail d'un ticket VALIDÉ par un humain
    record_intervention(...)                     enregistrement d'une intervention réalisée

AUCUN outil ne valide un ticket : la validation (EN ATTENTE -> VALIDÉ / REFUSÉ)
est réservée à un responsable humain, dans Streamlit ou via l'API FastAPI.
``create_ticket`` exige le jeton d'approbation signé émis par cette validation
humaine (lié au validateur et au contenu exact, usage unique, idempotent) :
l'agent LLM ne dispose jamais de ce jeton et ne reçoit pas cet outil.
Aucun outil ne pilote un équipement industriel.

Transports :
    - Streamable HTTP (défaut)  : python -m src.mcp.server        -> http://0.0.0.0:23000/mcp
    - STDIO                     : python -m src.mcp.server --stdio

Identité et autorisations (vérifiées côté serveur, jamais par le LLM) :
    l'appelant fournit une ASSERTION D'IDENTITÉ signée (JWT HMAC, audience
    maintidoc-mcp, 120 s) émise par le backend pour l'utilisateur authentifié :
        - HTTP  : en-tête  X-MaintiDoc-Actor: <assertion>
        - STDIO : champ _meta.maintidoc_actor de la requête tools/call
    L'identité n'est PAS un paramètre d'outil. Le serveur vérifie la signature,
    l'existence et l'état actif du compte en base, le rôle et le périmètre machines.
"""

from __future__ import annotations

import os
import sys

from mcp.server.fastmcp import Context, FastMCP

from src.maintenance import service, tickets
from src.security.permissions import AuthorizationError
from src.security.tokens import TokenError, verify_actor_assertion

MCP_HOST = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_PORT", "23000"))
TOOL_NAMES = ("get_equipment_history", "search_interventions", "get_open_tickets", "create_ticket_draft",
              "create_ticket", "record_intervention")

mcp = FastMCP(
    name="maintidoc-maintenance",
    instructions="Service de maintenance MaintiDoc : historique des interventions, recherche, tickets en cours, "
                 "préparation de brouillons de ticket (validation humaine obligatoire hors MCP) et "
                 "enregistrement d'interventions réalisées. Aucun pilotage d'équipement.",
    host=MCP_HOST,
    port=MCP_PORT,
)

ACTOR_HEADER = "x-maintidoc-actor"


def _actor_from_context(ctx: Context | None) -> dict:
    """Extraire et vérifier l'identité depuis le transport (jamais depuis les arguments)."""
    token = None
    if ctx is not None:
        rc = ctx.request_context
        request = getattr(rc, "request", None)
        if request is not None and hasattr(request, "headers"):
            token = request.headers.get(ACTOR_HEADER)
        if not token and rc.meta is not None:
            token = getattr(rc.meta, "maintidoc_actor", None) or (rc.meta.model_extra or {}).get(
                "maintidoc_actor")
    claims = verify_actor_assertion(token)
    return {**service.resolve_actor(claims["sub"]), "channel": "mcp"}


def _error(code: str, message: str) -> dict:
    return {"status": "error", "code": code, "message": message}


def _guard(fn):
    """Convertir les refus en réponses structurées (le refus est déjà journalisé)."""
    try:
        return fn()
    except (TokenError, AuthorizationError) as exc:
        return _error("forbidden", str(exc))
    except ValueError as exc:
        return _error("invalid_request", str(exc))


def _brief(t: dict) -> dict:
    return {k: t.get(k) for k in ("id", "equipment_id", "title", "status", "status_label", "priority", "origin",
                                  "created_by", "created_at", "symptoms", "diagnosis", "recommended_action")}


@mcp.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> dict:
    """Historique des interventions de maintenance d'un équipement.

    Args:
        equipment_id: identifiant de l'équipement (ex. "PMP-101", "CMP-204", "BRG-301").
    """
    return _guard(lambda: {"status": "ok",
                           **service.get_equipment_history(_actor_from_context(ctx), equipment_id)})


@mcp.tool()
def search_interventions(query: str, ctx: Context, equipment_id: str = "") -> dict:
    """Rechercher dans l'historique des interventions (symptômes, actions menées).

    Args:
        query: mots-clés en français (ex. "fuite garniture", "filtre colmaté").
        equipment_id: identifiant d'équipement optionnel pour restreindre la recherche.
    """
    return _guard(lambda: {"status": "ok", **tickets.search_interventions(
        _actor_from_context(ctx), query, equipment_id or None)})


@mcp.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> dict:
    """Tickets non clôturés (BROUILLON ou EN ATTENTE DE VALIDATION) du périmètre de l'utilisateur.

    Args:
        equipment_id: identifiant de l'équipement ; chaîne vide pour tout le périmètre.
    """
    def run():
        actor = _actor_from_context(ctx)
        items = [_brief(t) for t in tickets.list_tickets(actor, equipment_id=equipment_id or None)
                 if t["status"] in (tickets.BROUILLON, tickets.EN_ATTENTE)]
        return {"status": "ok", "equipment_id": equipment_id or None, "count": len(items), "tickets": items}

    return _guard(run)


@mcp.tool()
def create_ticket_draft(equipment_id: str, title: str, description: str, ctx: Context, symptoms: str = "",
                        diagnosis: str = "", probable_cause: str = "", recommended_action: str = "",
                        priority: str = "moyenne") -> dict:
    """Préparer une proposition de ticket au statut BROUILLON.

    Le ticket n'est JAMAIS validé par cet outil : l'auteur doit le soumettre puis un
    responsable humain le valide ou le refuse dans l'interface MaintiDoc.

    Args:
        equipment_id: identifiant de l'équipement (ex. "PMP-101").
        title: titre court de l'anomalie.
        description: description du problème constaté.
        symptoms: symptômes observés.
        diagnosis: diagnostic proposé (fondé sur la documentation).
        probable_cause: cause possible.
        recommended_action: action recommandée (aucune commande machine).
        priority: basse | moyenne | haute | critique.
    """
    def run():
        t = tickets.create_ticket(_actor_from_context(ctx), equipment_id, title=title, description=description,
                                  symptoms=symptoms, diagnosis=diagnosis, probable_cause=probable_cause,
                                  recommended_action=recommended_action, priority=priority, origin="agent_ia")
        return {"status": "draft_created", "ticket": _brief(t),
                "next_step": "L'auteur doit vérifier puis soumettre le brouillon ; un responsable humain décide."}

    return _guard(run)


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str, ctx: Context) -> dict:
    """Créer l'ordre de travail d'un ticket APPROUVÉ par un responsable humain.

    Exige le jeton d'approbation émis lors de la validation humaine : il est lié
    au validateur (qui doit être l'appelant), à l'équipement, au titre et à la
    description exacts, expire après 15 minutes et n'est utilisable qu'une fois.
    Rejouer le même jeton renvoie le même ordre de travail (aucun doublon).

    Args:
        equipment_id: identifiant de l'équipement (ex. "PMP-101").
        title: titre exact du ticket validé.
        description: description exacte du ticket validé.
        approval_token: jeton d'approbation humaine (jamais fourni par un LLM).
    """
    def run():
        r = tickets.register_approved_ticket(_actor_from_context(ctx), equipment_id, title, description,
                                             approval_token)
        t = r["ticket"]
        return {"status": r["status"], "idempotent": r["idempotent"], "work_order": t["work_order"],
                "ticket": {**_brief(t), "work_order": t["work_order"], "transmitted_at": t["transmitted_at"]}}

    return _guard(run)


@mcp.tool()
def record_intervention(equipment_id: str, date: str, symptom: str, action: str, ctx: Context,
                        technician: str = "", status: str = "cloturee") -> dict:
    """Enregistrer une intervention de maintenance RÉALISÉE dans l'historique.

    Réservé aux techniciens (dans leur périmètre machines) et aux responsables.

    Args:
        equipment_id: identifiant de l'équipement.
        date: date de l'intervention (AAAA-MM-JJ, pas dans le futur).
        symptom: symptôme constaté.
        action: action menée.
        technician: nom du technicien (par défaut : utilisateur authentifié).
        status: cloturee | en_cours.
    """
    return _guard(lambda: tickets.record_intervention(_actor_from_context(ctx), equipment_id, date, symptom,
                                                      action, technician, status))


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    tickets.init_schema()
    if "--stdio" in argv:
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
