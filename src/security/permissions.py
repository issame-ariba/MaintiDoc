"""
Contrôle d'accès côté serveur MaintiDoc (Étape A.3).

Principes de sécurité :
  - L'identité de l'utilisateur provient exclusivement du contexte
    authentifié (session Streamlit via src.security.auth).
  - Jamais d'acceptation d'identité fournie en paramètre libre par le modèle
    ou par l'appelant.
  - Refus par défaut si l'identité ou les permissions sont absentes.
  - Vérification du rôle et du statut actif à chaque opération sensible.
  - Journalisation des accès (accordés et refusés).

Rôles et permissions :
  - technicien  : consulter l'historique de ses machines assignées,
                  préparer des brouillons de ticket.
  - responsable : consuler l'historique de toutes les machines,
                  préparer des brouillons de ticket,
                  valider (confirmer) un ticket.

Aucun mot de passe n'est manipulé ici. Aucun compte par défaut n'est créé.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from src.security.auth import get_current_user, is_authenticated


# ---------------------------------------------------------------------------
# Exceptions d'autorisation
# ---------------------------------------------------------------------------

class AuthorizationError(PermissionError):
    """Levée quand une opération sensible est refusée (identité, rôle,
    périmètre ou statut actif insuffisant)."""


# ---------------------------------------------------------------------------
# Contexte authentifié (source unique de vérité)
# ---------------------------------------------------------------------------

import contextlib
import contextvars

_ACTING_USER: contextvars.ContextVar[dict | None] = contextvars.ContextVar("maintidoc_user", default=None)


@contextlib.contextmanager
def acting_as(user: dict):
    """Fixer l'identité authentifiée pour le code exécuté dans ce bloc.

    Utilisé par le backend (FastAPI, Streamlit) AVANT d'exécuter l'agent : les
    outils lisent l'identité ici, jamais dans leurs arguments (donc jamais via le LLM).
    """
    if not user or not user.get("email") or not user.get("role"):
        raise AuthorizationError("Accès refusé : identité incomplète.")
    token = _ACTING_USER.set({k: user[k] for k in ("id", "email", "role", "is_active", "channel") if k in user})
    try:
        yield
    finally:
        _ACTING_USER.reset(token)


def get_auth_context() -> dict:
    """Retourner le contexte de l'utilisateur authentifié.

    Ordre : identité fixée par le backend (acting_as), sinon session Streamlit.
    Lève AuthorizationError si aucun utilisateur n'est connecté ou si le
    compte est désactivé.
    """
    acting = _ACTING_USER.get()
    if acting is not None:
        if not acting.get("is_active", True):
            raise AuthorizationError("Accès refusé : compte utilisateur désactivé.")
        return {"is_active": True, **acting}
    if not is_authenticated():
        raise AuthorizationError(
            "Accès refusé : aucun utilisateur authentifié dans la session."
        )
    user = get_current_user()
    if not user or not user.get("is_active", False):
        raise AuthorizationError(
            "Accès refusé : compte utilisateur désactivé ou introuvable."
        )
    return user


def require_authenticated() -> dict:
    """Vérifier qu'un utilisateur est connecté et actif.

    Retourne le contexte utilisateur. Lève AuthorizationError sinon.
    """
    return get_auth_context()


def require_role(required_role: str) -> dict:
    """Vérifier que l'utilisateur connecté possède le rôle requis.

    Retourne le contexte utilisateur. Lève AuthorizationError sinon.
    """
    user = get_auth_context()
    if user.get("role") != required_role:
        raise AuthorizationError(
            f"Accès refusé : le rôle '{required_role}' est requis "
            f"(rôle actuel : {user.get('role')})."
        )
    return user


# ---------------------------------------------------------------------------
# Périmètre d'accès aux machines
# ---------------------------------------------------------------------------

def _machine_scope(user: dict) -> Optional[set[str]]:
    """Retourner l'ensemble des codes machines accessibles à l'utilisateur.

    - responsable : None (toutes les machines accessibles).
    - technicien  : ensemble des machines assignées (via table user_machines).
    """
    from src.database.connection import get_connection

    role = user.get("role")
    if role == "responsable":
        return None  # toutes les machines

    email = user.get("email")
    if not email:
        return set()

    with get_connection() as conn:
        conn.autocommit = True
        rows = conn.execute(
            """SELECT machine_code FROM user_machines WHERE user_email = %s""",
            (email,),
        ).fetchall()
    return {r[0] for r in rows}


def check_machine_access(user: dict, machine_code: str) -> None:
    """Vérifier que l'utilisateur peut accéder à la machine donnée.

    Lève AuthorizationError si le périmètre ne couvre pas la machine.
    """
    scope = _machine_scope(user)
    if scope is None:
        return  # responsable : accès à toutes
    if machine_code not in scope:
        raise AuthorizationError(
            f"Accès refusé : la machine '{machine_code}' n'est pas dans "
            f"votre périmètre d'accès."
        )


# ---------------------------------------------------------------------------
# Journalisation des accès
# ---------------------------------------------------------------------------

def log_access(
    action: str,
    user_email: Optional[str],
    role: Optional[str],
    granted: bool,
    reason: str,
) -> None:
    """Journaliser une tentative d'accès (accordée ou refusée).

    Écrit dans la table access_logs (créée si nécessaire, non destructive).
    """
    from src.database.connection import get_connection

    init_audit_tables()
    with get_connection() as conn:
        conn.autocommit = True
        conn.execute(
            """CREATE TABLE IF NOT EXISTS access_logs (
                    id            SERIAL PRIMARY KEY,
                    action        TEXT NOT NULL,
                    user_email    TEXT,
                    role          TEXT,
                    granted       BOOLEAN NOT NULL,
                    reason        TEXT NOT NULL,
                    created_at    TEXT NOT NULL
                )""",
        )
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        conn.execute(
            """INSERT INTO access_logs
               (action, user_email, role, granted, reason, created_at)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (action, user_email, role, granted, reason, now),
        )


def init_audit_tables() -> None:
    """Créer la table de journalisation d'accès si nécessaire (non destructive)."""
    from src.database.connection import get_connection

    with get_connection() as conn:
        conn.autocommit = True
        conn.execute(
            """CREATE TABLE IF NOT EXISTS access_logs (
                    id            SERIAL PRIMARY KEY,
                    action        TEXT NOT NULL,
                    user_email    TEXT,
                    role          TEXT,
                    granted       BOOLEAN NOT NULL,
                    reason        TEXT NOT NULL,
                    created_at    TEXT NOT NULL
                )""",
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS user_machines (
                    user_email   TEXT NOT NULL,
                    machine_code TEXT NOT NULL,
                    PRIMARY KEY (user_email, machine_code)
                )""",
        )


# ---------------------------------------------------------------------------
# Vérifications combinées pour les opérations de maintenance
# ---------------------------------------------------------------------------

def _validate_actor(user: dict, allowed_roles: tuple[str, ...]) -> None:
    """Valider un acteur explicite (ex. utilisateur résolu côté serveur MCP).

    L'acteur doit être actif et porter l'un des rôles autorisés.
    Lève AuthorizationError sinon (refus par défaut).
    """
    if not user or not user.get("is_active", False):
        raise AuthorizationError(
            "Accès refusé : compte utilisateur désactivé ou introuvable."
        )
    if user.get("role") not in allowed_roles:
        raise AuthorizationError(
            f"Accès refusé : rôle requis {allowed_roles} "
            f"(rôle actuel : {user.get('role')})."
        )


def assert_can_view_history(user: dict, machine_code: str = "") -> None:
    """Autoriser la consultation de l'historique.

    - technicien : machines de son périmètre uniquement (ou toutes si vide).
    - responsable : toutes les machines.
    """
    _validate_actor(user, ("technicien", "responsable"))
    if machine_code:
        check_machine_access(user, machine_code)


def assert_can_prepare_ticket(user: dict, machine_code: str) -> None:
    """Autoriser la préparation d'un brouillon de ticket."""
    _validate_actor(user, ("technicien", "responsable"))
    check_machine_access(user, machine_code)


def assert_can_confirm_ticket(user: dict) -> None:
    """Autoriser la validation d'un ticket (responsable uniquement)."""
    _validate_actor(user, ("responsable",))
