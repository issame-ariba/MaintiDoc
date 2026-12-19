"""
Jetons signés MaintiDoc (Étapes 3 et 4 — validation humaine et identité MCP).

Deux types de jetons HMAC-SHA256 (JWT, PyJWT), chacun avec une audience
distincte et une clé dérivée distincte, de sorte qu'un jeton d'un type ne
puisse jamais être rejoué comme un autre :

1. Assertion d'identité (audience ``maintidoc-mcp``) : émise par le backend
   (FastAPI / Streamlit / bot via FastAPI) pour l'utilisateur authentifié et
   transmise au serveur MCP dans l'en-tête HTTP ``X-MaintiDoc-Actor``.
   Courte durée (120 s). Le serveur MCP ne fait jamais confiance à une
   identité passée en argument d'outil (donc jamais au LLM).

2. Jeton d'approbation (audience ``maintidoc-ticket-approval``) : émis
   UNIQUEMENT par l'endpoint d'approbation après le clic explicite de
   l'utilisateur sur le contenu affiché. Il contient :
       sub             e-mail de l'utilisateur qui approuve
       draft_id        brouillon approuvé
       equipment_id    équipement
       content_sha256  empreinte du contenu exact (équipement, titre, description)
       exp             expiration (10 min par défaut)
       jti             identifiant unique (consommé une seule fois en base)

Le secret provient de ``MAINTIDOC_SECRET_KEY`` (obligatoire en production).
En développement, s'il est absent, un secret aléatoire est créé une fois dans
``data/.secrets/dev_secret_key`` (fichier ignoré par Git) pour que l'API et le
serveur MCP, lancés dans des processus différents, partagent la même clé.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from functools import lru_cache
from pathlib import Path

import jwt

from src.config import PROJECT_ROOT

ACTOR_AUDIENCE = "maintidoc-mcp"
APPROVAL_AUDIENCE = "maintidoc-ticket-approval"
ISSUER = "maintidoc-backend"
ACTOR_TTL_S = int(os.getenv("MCP_ACTOR_TTL_SECONDS", "120"))
APPROVAL_TTL_S = int(os.getenv("APPROVAL_TOKEN_TTL_SECONDS", "600"))
_DEV_SECRET_FILE = PROJECT_ROOT / "data" / ".secrets" / "dev_secret_key"


class TokenError(PermissionError):
    """Jeton absent, invalide, expiré, d'une mauvaise audience ou falsifié."""


@lru_cache(maxsize=1)
def _master_secret() -> bytes:
    value = os.getenv("MAINTIDOC_SECRET_KEY", "").strip()
    if value:
        if len(value) < 32:
            raise RuntimeError("MAINTIDOC_SECRET_KEY doit contenir au moins 32 caractères.")
        return value.encode()
    if os.getenv("MAINTIDOC_ENV", "dev").lower() == "production":
        raise RuntimeError("MAINTIDOC_SECRET_KEY est obligatoire en production.")
    _DEV_SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not _DEV_SECRET_FILE.is_file():
        _DEV_SECRET_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    return _DEV_SECRET_FILE.read_text(encoding="utf-8").strip().encode()


def _key(purpose: str) -> bytes:
    """Clé dérivée par usage (séparation des domaines)."""
    return hmac.new(_master_secret(), purpose.encode(), hashlib.sha256).digest()


def content_hash(equipment_id: str, title: str, description: str) -> str:
    """Empreinte canonique du contenu EXACT d'un ticket."""
    canonical = json.dumps(
        {"equipment_id": equipment_id.strip().upper(), "title": title.strip(),
         "description": description.strip()},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Assertion d'identité pour le serveur MCP
# ---------------------------------------------------------------------------
def issue_actor_assertion(email: str, role: str, ttl_s: int = ACTOR_TTL_S) -> str:
    now = int(time.time())
    return jwt.encode(
        {"sub": email.strip().lower(), "role": role, "aud": ACTOR_AUDIENCE, "iss": ISSUER,
         "iat": now, "exp": now + ttl_s, "jti": uuid.uuid4().hex},
        _key("mcp-actor"), algorithm="HS256",
    )


def verify_actor_assertion(token: str | None) -> dict:
    if not token:
        raise TokenError("Identité MCP absente (en-tête X-MaintiDoc-Actor requis).")
    try:
        return jwt.decode(token, _key("mcp-actor"), algorithms=["HS256"],
                          audience=ACTOR_AUDIENCE, issuer=ISSUER,
                          options={"require": ["exp", "sub", "aud", "iss"]})
    except jwt.ExpiredSignatureError:
        raise TokenError("Identité MCP expirée.") from None
    except jwt.PyJWTError as exc:
        raise TokenError(f"Identité MCP invalide ({exc.__class__.__name__}).") from None


# ---------------------------------------------------------------------------
# Jeton d'approbation humaine
# ---------------------------------------------------------------------------
def issue_approval_token(email: str, draft_id: int, equipment_id: str, title: str,
                         description: str, ttl_s: int = APPROVAL_TTL_S) -> tuple[str, dict]:
    now = int(time.time())
    claims = {
        "sub": email.strip().lower(), "aud": APPROVAL_AUDIENCE, "iss": ISSUER,
        "iat": now, "exp": now + ttl_s, "jti": uuid.uuid4().hex,
        "draft_id": int(draft_id), "equipment_id": equipment_id.strip().upper(),
        "content_sha256": content_hash(equipment_id, title, description),
    }
    return jwt.encode(claims, _key("ticket-approval"), algorithm="HS256"), claims


def verify_approval_token(token: str | None, *, actor_email: str, equipment_id: str,
                          title: str, description: str) -> dict:
    """Vérifier signature, audience, expiration, identité et contenu exact.

    La consommation unique (jti) est vérifiée en base par le service de
    maintenance, dans la même transaction que la création du ticket.
    """
    if not token:
        raise TokenError("approval_token manquant : approbation humaine requise.")
    try:
        claims = jwt.decode(token, _key("ticket-approval"), algorithms=["HS256"],
                            audience=APPROVAL_AUDIENCE, issuer=ISSUER,
                            options={"require": ["exp", "sub", "jti", "aud", "iss"]})
    except jwt.ExpiredSignatureError:
        raise TokenError("approval_token expiré : nouvelle approbation requise.") from None
    except jwt.PyJWTError as exc:
        raise TokenError(f"approval_token invalide ({exc.__class__.__name__}).") from None
    if not hmac.compare_digest(claims["sub"], actor_email.strip().lower()):
        raise TokenError("approval_token émis pour un autre utilisateur.")
    if claims.get("equipment_id") != equipment_id.strip().upper():
        raise TokenError("approval_token émis pour un autre équipement.")
    if not hmac.compare_digest(claims.get("content_sha256", ""),
                               content_hash(equipment_id, title, description)):
        raise TokenError("Le contenu du ticket diffère du contenu approuvé.")
    return claims
