"""
Client MCP MaintiDoc (Étape B.1 — Agentique et MCP).

Le client MCP lit l'identité de l'utilisateur depuis le contexte
authentifié : soit la session Streamlit (interface web), soit un
``user_email`` explicite fourni par l'appelant (backend FastAPI, bot
Telegram/Discord) après validation de ce dernier côté serveur.
Le serveur MCP ne reçoit jamais d'identité fournie par le modèle : il
vérifie en base que l'utilisateur existe et est actif.

Le client gère également l'approbation humaine : quand create_ticket
retourne un statut "pending_approval", l'appelant doit attendre la
validation humaine explicite d'un responsable.
"""

from __future__ import annotations

from typing import Optional

from src.security.auth import get_current_user, is_authenticated
from src.security.permissions import AuthorizationError

# Import du serveur MCP (mode in-process pour les tests et l'intégration LangGraph)
from src.mcp import legacy_server as mcp_server


class MCPClientError(RuntimeError):
    """Erreur côté client MCP (identité manquante, refus d'accès, etc.)."""


def _require_authenticated_email() -> str:
    """Retourner l'email de l'utilisateur connecté, ou lever une erreur."""
    if not is_authenticated():
        raise MCPClientError(
            "Accès refusé : aucun utilisateur authentifié dans la session."
        )
    user = get_current_user()
    if not user or not user.get("is_active", False):
        raise MCPClientError(
            "Accès refusé : compte utilisateur désactivé ou introuvable."
        )
    return user["email"]


def _resolve_email(user_email: Optional[str] = None) -> str:
    """Résoudre l'email utilisateur.

    Si ``user_email`` est fourni (contexte FastAPI / bot déjà authentifié),
    il est retourné tel quel (le serveur MCP le vérifiera en base).
    Sinon, l'identité provient de la session Streamlit authentifiée.
    """
    if user_email and str(user_email).strip():
        return str(user_email).strip().lower()
    return _require_authenticated_email()


def get_equipment_history(
    equipment_id: str, user_email: Optional[str] = None
) -> dict:
    """Consulter l'historique des interventions d'un équipement via MCP.

    L'identité utilisateur provient du contexte authentifié (session
    Streamlit ou user_email explicite pour le backend/bot).
    """
    email = _resolve_email(user_email)
    return mcp_server.get_equipment_history(equipment_id, email)


def get_open_tickets(
    equipment_id: Optional[str] = None,
    user_email: Optional[str] = None,
) -> dict:
    """Consulter les tickets ouverts via MCP.

    L'identité utilisateur provient du contexte authentifié.
    """
    email = _resolve_email(user_email)
    return mcp_server.get_open_tickets(equipment_id, email)


def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: Optional[str] = None,
    user_email: Optional[str] = None,
) -> dict:
    """Préparer un brouillon de ticket via MCP.

    Retourne un dict avec un champ "requires_human_approval". Quand True,
    l'appelant doit attendre la validation humaine explicite d'un
    responsable avant toute confirmation.

    approval_token : jeton lié au contenu exact. Si None, le client le
    calcule (l'appel explicite constitue l'approbation du contenu).
    Le serveur recalcule et compare.
    L'identité du créateur provient du contexte authentifié (jamais
    d'un paramètre libre du modèle).
    """
    email = _resolve_email(user_email)
    token = approval_token or mcp_server.compute_approval_token(
        equipment_id, title, description
    )
    return mcp_server.create_ticket(equipment_id, title, description, token, email)


def confirm_ticket(
    ticket_id: int, user_email: Optional[str] = None
) -> dict:
    """Confirmer un brouillon via MCP (responsable uniquement, vérifié serveur).

    L'identité du validateur provient du contexte authentifié.
    """
    email = _resolve_email(user_email)
    return mcp_server.confirm_ticket(int(ticket_id), email)


def compute_approval_token(equipment_id: str, title: str, description: str) -> str:
    """Calculer le jeton d'approbation d'un contenu de ticket (voir serveur)."""
    return mcp_server.compute_approval_token(equipment_id, title, description)


def is_mcp_available(user_email: Optional[str] = None) -> bool:
    """Retourner True si le client MCP peut être utilisé.

    Quand ``user_email`` est fourni, vérifie que l'utilisateur existe et
    est actif en base (via le serveur). Sinon, vérifie la session
    Streamlit.
    """
    try:
        _resolve_email(user_email)
        # Vérification côté serveur que l'utilisateur existe et est actif.
        mcp_server._resolve_user(_resolve_email(user_email))
        return True
    except (MCPClientError, AuthorizationError, ValueError):
        return False
