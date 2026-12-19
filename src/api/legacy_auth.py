"""
Authentification JWT pour le backend FastAPI MaintiDoc (Étape 4).

L'identité de l'utilisateur provient exclusivement du token JWT signé,
délivré après vérification du mot de passe Argon2id contre la base de
données (modèle `users` créé à l'étape A.1).

Le token contient l'e-mail et le rôle de l'utilisateur. Il est transmis
dans l'en-tête ``Authorization: Bearer <token>`` à chaque requête
sensible. Le serveur MCP reçoit l'e-mail depuis ce token (contexte
authentifié côté backend), jamais depuis un paramètre libre du modèle.
"""

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt

from src.database.models import get_user_by_email, verify_password

# Clé secrète : variable d'environnement obligatoire en production.
# Valeur par défaut générée aléatoirement uniquement pour le développement local.
SECRET_KEY = os.getenv("JWT_SECRET_KEY") or os.urandom(32).hex()
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60"))


def create_access_token(
    data: dict, expires_delta: Optional[timedelta] = None
) -> str:
    """Créer un jeton JWT signé contenant les claims de l'utilisateur."""
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Décoder et valider un jeton JWT. Retourne le payload ou None."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        return None


def authenticate_user(email: str, password: str) -> Optional[dict]:
    """Vérifier les identifiants et retourner l'utilisateur public si valide.

    Retourne None si l'e-mail est inconnu, le mot de passe incorrect ou le
    compte désactivé (pas de distinction pour ne pas révéler l'existence
    d'un compte).
    """
    if not verify_password(email, password):
        return None
    user = get_user_by_email(email)
    if not user or not user.get("is_active", False):
        return None
    return user


def user_from_token(token: str) -> Optional[dict]:
    """Résoudre l'utilisateur courant à partir d'un jeton JWT.

    Retourne le dict utilisateur (id, email, role, is_active) ou None si
    le token est invalide, expiré, ou si le compte n'existe plus / est
    désactivé.
    """
    payload = decode_access_token(token)
    if not payload:
        return None
    email = payload.get("sub") or payload.get("email")
    if not email:
        return None
    user = get_user_by_email(email)
    if not user or not user.get("is_active", False):
        return None
    return user
