"""
Serveur MCP MaintiDoc (Étape B.1 — Agentique et MCP).

Transport : STDIO (standard MCP JSON-RPC 2.0).
Le serveur expose quatre outils de maintenance :
  - get_equipment_history(equipment_id, user_email)
  - get_open_tickets(equipment_id, user_email)
  - create_ticket(equipment_id, title, description, approval_token, user_email)
  - confirm_ticket(ticket_id, user_email)

L'identité de l'utilisateur (user_email) est fournie par le client MCP, qui la
lit depuis la session Streamlit authentifiée. Le serveur NE FAIT JAMAIS
confiance à l'identité fournie par le modèle : il vérifie que l'email existe,
est actif, et possède les rôles/permissions requis.

Refus par défaut si l'identité ou les permissions sont absentes.
Journalisation de tous les accès (accordés et refusés).
Aucun pilotage de machine : create_ticket ne crée qu'un brouillon, et
confirm_ticket exige le rôle responsable.
"""

import hashlib
import hmac
from typing import Optional

from mcp.server.fastmcp import FastMCP

from src.security.permissions import (
    AuthorizationError,
    assert_can_confirm_ticket,
    assert_can_prepare_ticket,
    assert_can_view_history,
    check_machine_access,
    log_access,
)
from src.database.models import (
    confirm_ticket as _db_confirm_ticket,
    create_ticket_draft,
    get_user_by_email,
    init_auth_tables,
    init_maintenance_tables,
    list_interventions,
    list_machines,
    list_tickets,
)

mcp = FastMCP("MaintiDoc-Maintenance")


def compute_approval_token(equipment_id: str, title: str, description: str) -> str:
    """Jeton d'approbation lié au contenu exact du ticket.

    Hash tronqué (16 hex) de ``machine|titre|description`` normalisés.
    Le client le calcule après validation humaine explicite du contenu ;
    le serveur le recalcule et compare en temps constant.
    """
    content = f"{equipment_id.strip().upper()}|{title.strip()}|{description.strip()}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def _resolve_user(user_email: str) -> dict:
    """Résoudre et vérifier l'utilisateur depuis son email.

    Lève AuthorizationError si l'utilisateur est introuvable, inactif ou
    si l'email est vide/malformé.
    """
    if not user_email or not user_email.strip():
        raise AuthorizationError(
            "Accès refusé : identité utilisateur manquante (user_email requis)."
        )
    init_auth_tables()
    try:
        user = get_user_by_email(user_email.strip())
    except ValueError:
        raise AuthorizationError(
            f"Accès refusé : email invalide ({user_email!r})."
        ) from None
    if not user or not user.get("is_active", False):
        raise AuthorizationError(
            f"Accès refusé : utilisateur {user_email} introuvable ou désactivé."
        )
    return user


def _log(action: str, user_email: str, role: str, granted: bool, reason: str) -> None:
    try:
        log_access(action, user_email, role, granted, reason)
    except Exception:
        # La journalisation ne doit jamais faire échouer l'outil métier
        pass


def _resolve_and_log(action: str, user_email: str) -> dict:
    """Résoudre l'utilisateur ; journaliser le refus si la résolution échoue."""
    try:
        return _resolve_user(user_email)
    except AuthorizationError as e:
        _log(action, (user_email or "").strip().lower(), "", False, str(e))
        raise


# ---------------------------------------------------------------------------
# Outil 1 : get_equipment_history
# ---------------------------------------------------------------------------

@mcp.tool()
def get_equipment_history(equipment_id: str, user_email: str) -> dict:
    """Consulter l'historique des interventions d'un équipement.

    Args:
        equipment_id: code machine (ex. "PMP-101").
        user_email: email de l'utilisateur authentifié (fourni par le client MCP).
    """
    user = _resolve_and_log("get_equipment_history", user_email)
    machine_code = equipment_id.strip().upper()
    try:
        assert_can_view_history(user, machine_code)
        interventions = list_interventions(machine_code, limit=20)
        machines = list_machines(machine_code)
    except AuthorizationError as e:
        _log("get_equipment_history", user["email"], user["role"], False, str(e))
        raise
    except Exception as e:
        _log("get_equipment_history", user["email"], user["role"], False, f"erreur: {e}")
        raise
    _log("get_equipment_history", user["email"], user["role"], True,
         f"machine={machine_code}, {len(interventions)} interventions")
    return {
        "equipment_id": machine_code,
        "machines": machines,
        "interventions": interventions,
        "accessible_by": user["email"],
        "role": user["role"],
    }


# ---------------------------------------------------------------------------
# Outil 2 : get_open_tickets
# ---------------------------------------------------------------------------

@mcp.tool()
def get_open_tickets(equipment_id: Optional[str] = None, user_email: str = "") -> dict:
    """Consulter les tickets ouverts (non confirmés) dans le périmètre de l'utilisateur.

    Args:
        equipment_id: code machine optionnel (filtre par équipement).
        user_email: email de l'utilisateur authentifié (fourni par le client MCP).
    """
    user = _resolve_and_log("get_open_tickets", user_email)
    init_maintenance_tables()

    machine_code = equipment_id.strip().upper() if equipment_id else ""
    try:
        if machine_code:
            check_machine_access(user, machine_code)
        filtered = []
        for t in list_tickets(actor=user):
            if t["statut"] == "confirmed":
                continue
            if machine_code and t["machine_code"] != machine_code:
                continue
            if user["role"] != "responsable":
                try:
                    check_machine_access(user, t["machine_code"])
                except AuthorizationError:
                    continue
            filtered.append(t)
    except AuthorizationError as e:
        _log("get_open_tickets", user["email"], user["role"], False, str(e))
        raise
    except Exception as e:
        _log("get_open_tickets", user["email"], user["role"], False, f"erreur: {e}")
        raise
    _log("get_open_tickets", user["email"], user["role"], True,
         f"{len(filtered)} tickets ouverts")
    return {
        "tickets": filtered,
        "count": len(filtered),
        "accessible_by": user["email"],
        "role": user["role"],
    }


# ---------------------------------------------------------------------------
# Outil 3 : create_ticket
# ---------------------------------------------------------------------------

@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    user_email: str,
) -> dict:
    """Préparer un brouillon de ticket (statut='draft').

    Le ticket N'EST PAS confirmé automatiquement. Une validation humaine
    explicite est obligatoire (outil confirm_ticket, rôle responsable).

    Args:
        equipment_id: code machine concerné.
        title: titre de l'anomalie.
        description: description technique.
        approval_token: jeton d'approbation lié au contenu exact
                        (voir compute_approval_token).
        user_email: email de l'utilisateur authentifié (fourni par le client MCP).
    """
    user = _resolve_and_log("create_ticket", user_email)
    machine_code = equipment_id.strip().upper()
    title_clean = title.strip()
    description_clean = description.strip()

    try:
        assert_can_prepare_ticket(user, machine_code)
    except AuthorizationError as e:
        _log("create_ticket", user["email"], user["role"], False, str(e))
        raise

    expected_token = compute_approval_token(machine_code, title_clean, description_clean)
    if not approval_token or not hmac.compare_digest(str(approval_token), expected_token):
        _log("create_ticket", user["email"], user["role"], False,
             f"approval_token invalide pour machine {machine_code}")
        return {
            "status": "rejected",
            "reason": "approval_token invalide : le jeton ne correspond pas au contenu du ticket.",
            "machine_code": machine_code,
        }

    try:
        # Idempotence : un brouillon identique existant est retourné tel quel.
        for t in list_tickets(actor=user):
            if (
                t["statut"] == "draft"
                and t["machine_code"] == machine_code
                and t["titre"] == title_clean
                and t["description"] == description_clean
            ):
                _log("create_ticket", user["email"], user["role"], True,
                     f"brouillon #{t['id']} déjà existant (idempotent) pour {machine_code}")
                return {
                    "status": "pending_approval",
                    "message": "Brouillon identique déjà existant : aucun doublon créé.",
                    "ticket": t,
                    "content_hash": expected_token,
                    "requires_human_approval": True,
                    "idempotent": True,
                }
        draft = create_ticket_draft(
            machine_code, title_clean, description_clean, "moyenne", actor=user
        )
    except AuthorizationError as e:
        _log("create_ticket", user["email"], user["role"], False, str(e))
        raise
    except ValueError as e:
        _log("create_ticket", user["email"], user["role"], False, str(e))
        return {"status": "error", "reason": str(e), "machine_code": machine_code}
    _log("create_ticket", user["email"], user["role"], True,
         f"brouillon #{draft['id']} créé pour machine {machine_code}")
    return {
        "status": "pending_approval",
        "message": "Brouillon créé. Validation humaine obligatoire par un responsable avant confirmation.",
        "ticket": draft,
        "content_hash": expected_token,
        "requires_human_approval": True,
        "idempotent": False,
    }


# ---------------------------------------------------------------------------
# Outil 4 : confirm_ticket (validation humaine, responsable uniquement)
# ---------------------------------------------------------------------------

@mcp.tool()
def confirm_ticket(ticket_id: int, user_email: str) -> dict:
    """Confirmer un brouillon de ticket (draft -> confirmed).

    Réservé au rôle responsable, vérifié côté serveur. Le validateur est
    l'utilisateur résolu depuis user_email (fourni par le client MCP depuis
    la session authentifiée), jamais un paramètre libre du modèle.

    Args:
        ticket_id: identifiant du brouillon à confirmer.
        user_email: email de l'utilisateur authentifié (fourni par le client MCP).
    """
    user = _resolve_and_log("confirm_ticket", user_email)
    try:
        assert_can_confirm_ticket(user)
        result = _db_confirm_ticket(int(ticket_id), actor=user)
    except AuthorizationError as e:
        _log("confirm_ticket", user["email"], user["role"], False, str(e))
        raise
    except ValueError as e:
        _log("confirm_ticket", user["email"], user["role"], False, str(e))
        return {"status": "error", "reason": str(e)}
    _log("confirm_ticket", user["email"], user["role"], True,
         f"ticket #{ticket_id} confirmé")
    return {
        "status": "confirmed",
        "ticket": result,
        "message": f"Ticket #{ticket_id} confirmé par {user['email']}.",
    }


# ---------------------------------------------------------------------------
# Point d'entrée STDIO (transport MCP standard)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
