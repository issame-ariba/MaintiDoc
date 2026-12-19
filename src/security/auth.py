"""
Module d'authentification MaintiDoc (Étape A.2).

Séparation claire :
  - authentification : qui est l'utilisateur ? (email + mot de passe hashé Argon2id)
  - autorisation     : que peut-il faire ? (rôle technicien / responsable)

La session utilisateur est stockée dans st.session_state. Ce mécanisme
suffit pour protéger l'interface Streamlit, mais ne constitue pas à lui seul
une authentification de niveau production (pas de jeton signé, pas de durée
de vie de session côté serveur, pas de protection CSRF native). Ces limites
sont documentées et devront être traitées en phase de durcissement.

Aucun mot de passe n'est stocké en clair, ni dans le code, ni dans les logs,
ni dans Git.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from src.database.models import (
    ROLE_RESPONSABLE,
    ROLE_TECHNICIEN,
    get_user_by_email,
    verify_password,
)

# Clés de session Streamlit (préfixées pour éviter toute collision)
_SESSION_AUTH = "_maintidoc_auth"
_SESSION_USER = "_maintidoc_user"
_SESSION_ROLE = "_maintidoc_role"
_SESSION_EMAIL = "_maintidoc_email"


def _audit(action: str, email: Optional[str], role: Optional[str],
           granted: bool, reason: str) -> None:
    """Journaliser un événement d'authentification (A.6), sans mot de passe.

    Import paresseux (évite le cycle auth <-> permissions). Un échec
    d'écriture du journal ne doit jamais empêcher l'authentification.
    """
    try:
        from src.security.permissions import log_access

        log_access(action, (email or "").strip().lower() or None, role, granted, reason)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Logique métier (testable indépendamment de Streamlit)
# ---------------------------------------------------------------------------

def authenticate(email: str, password: str) -> Optional[dict]:
    """Authentifier un utilisateur.

    Retourne un dict {email, role, is_active} si les identifiants sont valides
    et le compte actif, sinon None.

    IMPORTANT : ne distingue pas "email inconnu" de "mot de passe incorrect",
    afin de ne pas révéler l'existence d'une adresse e-mail.
    """
    if not email or not password:
        _audit("login", email, None, False, "identifiants vides")
        return None
    if not verify_password(email, password):
        _audit("login", email, None, False, "mot de passe incorrect ou email inconnu")
        return None
    user = get_user_by_email(email)
    if not user or not user.get("is_active", False):
        _audit("login", email, (user or {}).get("role"), False, "compte désactivé ou introuvable")
        return None
    _audit("login", user["email"], user["role"], True, "authentification réussie")
    return {
        "email": user["email"],
        "role": user["role"],
        "is_active": user["is_active"],
    }


# ---------------------------------------------------------------------------
# Gestion de la session Streamlit
# ---------------------------------------------------------------------------

def is_authenticated() -> bool:
    """Retourner True si un utilisateur est connecté dans la session courante."""
    return bool(st.session_state.get(_SESSION_AUTH, False))


def get_current_user() -> Optional[dict]:
    """Retourner les informations de l'utilisateur connecté (sans le hash)."""
    if not is_authenticated():
        return None
    return {
        "email": st.session_state.get(_SESSION_EMAIL),
        "role": st.session_state.get(_SESSION_ROLE),
        "is_active": st.session_state.get(_SESSION_AUTH, False),
    }


def get_current_role() -> Optional[str]:
    """Retourner le rôle de l'utilisateur connecté, ou None."""
    if not is_authenticated():
        return None
    return st.session_state.get(_SESSION_ROLE)


def is_authorized(role: str) -> bool:
    """Vérifier si l'utilisateur connecté possède le rôle requis."""
    if not is_authenticated():
        return False
    return st.session_state.get(_SESSION_ROLE) == role


def login_user(email: str, role: str) -> None:
    """Marquer l'utilisateur comme connecté dans la session."""
    st.session_state[_SESSION_AUTH] = True
    st.session_state[_SESSION_EMAIL] = email
    st.session_state[_SESSION_ROLE] = role
    _audit("login_session", email, role, True, "session ouverte")


def logout_user() -> None:
    """Supprimer les informations d'authentification de la session."""
    email = st.session_state.get(_SESSION_EMAIL)
    role = st.session_state.get(_SESSION_ROLE)
    for key in (_SESSION_AUTH, _SESSION_USER, _SESSION_ROLE, _SESSION_EMAIL):
        st.session_state.pop(key, None)
    _audit("logout", email, role, True, "session fermée")


# ---------------------------------------------------------------------------
# Rendu Streamlit (interface)
# ---------------------------------------------------------------------------

def render_login_form() -> bool:
    """Afficher le formulaire de connexion.

    Retourne True si la connexion a réussi, False sinon.
    Aucune information n'est révélée sur l'existence d'une adresse e-mail.
    """
    st.title("🔐 Connexion — MaintiDoc")
    st.caption("Authentification requise pour accéder à l'assistant documentaire.")

    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Adresse e-mail", placeholder="nom.prenom@entreprise.com")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter", type="primary")

    if submitted:
        if not email or not password:
            st.error("Veuillez renseigner votre adresse e-mail et votre mot de passe.")
            return False
        user = authenticate(email, password)
        if user is None:
            # Message générique : ne révèle pas si l'email existe.
            st.error("Identifiants invalides ou compte désactivé.")
            return False
        login_user(user["email"], user["role"])
        st.success(f"Connecté en tant que {user['email']} ({user['role']}).")
        st.rerun()
    return False


def render_sidebar_auth() -> None:
    """Afficher l'utilisateur connecté et un bouton de déconnexion dans la sidebar."""
    if not is_authenticated():
        return
    user = get_current_user()
    st.sidebar.divider()
    st.sidebar.subheader("👤 Session")
    st.sidebar.caption(f"E-mail : {user['email']}")
    st.sidebar.caption(f"Rôle : {user['role']}")
    if st.sidebar.button("Déconnexion", type="secondary", width="stretch", icon=":material/logout:"):
        logout_user()
        st.rerun()


def require_auth() -> bool:
    """Vérifier l'authentification avant d'accéder à l'application.

    Si l'utilisateur n'est pas connecté, affiche le formulaire de connexion
    et retourne False (l'appelant doit appeler st.stop()).

    Retourne True si l'utilisateur est connecté.
    """
    if not is_authenticated():
        render_login_form()
        return False
    return True
