"""
Validation humaine puis création de l'ordre de travail via MCP.

Séquence commune à Streamlit, FastAPI et au bot Telegram :

    1. tickets.validate_ticket(...)  responsable humain, contenu affiché vérifié
                                      -> statut VALIDÉ + jeton d'approbation signé
    2. MCP create_ticket(equipment_id, title, description, approval_token)
                                      -> le serveur MCP vérifie le jeton et crée
                                         l'ordre de travail (idempotent)

Le jeton ne transite qu'entre le backend et le serveur MCP : il n'est jamais
affiché, journalisé en clair ni transmis à un LLM. Si le serveur MCP est
indisponible, le ticket reste VALIDÉ « non transmis » et peut être retransmis
plus tard par le même responsable (nouveau jeton).
"""

from __future__ import annotations

from src.maintenance import tickets


def _transmit(user: dict, ticket: dict, token: str) -> dict:
    from src.mcp import client as mcp

    res = mcp.transmit_validated(user, ticket, token)
    return {k: v for k, v in res.items() if k != "ticket"} | (
        {"work_order": res["ticket"].get("work_order")} if isinstance(res.get("ticket"), dict) else {})


def validate_and_transmit(user: dict, ticket_id: int, comment: str = "", expected_hash: str | None = None) -> dict:
    """Valider (humain) puis transmettre via MCP. Retourne {ticket, transmission}."""
    validated = tickets.validate_ticket(user, ticket_id, comment, expected_hash)
    token = validated.pop("approval_token")
    transmission = _transmit(user, validated, token)
    return {"ticket": tickets.get_ticket(user, ticket_id), "transmission": transmission}


def retransmit(user: dict, ticket_id: int) -> dict:
    """Retransmettre un ticket VALIDÉ non transmis (nouveau jeton, même validateur)."""
    token = tickets.reissue_approval(user, ticket_id)
    ticket = tickets.get_ticket(user, ticket_id)
    transmission = _transmit(user, ticket, token)
    return {"ticket": tickets.get_ticket(user, ticket_id), "transmission": transmission}
