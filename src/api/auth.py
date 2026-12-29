"""
Identités, sessions et liaison Telegram pour le backend FastAPI (Étape 4 — L4.2).

- Connexion : e-mail + mot de passe (Argon2id, table users) -> jeton d'accès JWT
  HS256 (PyJWT, clé dérivée « api-session ») + SESSION côté serveur (table
  api_sessions). La déconnexion révoque la session : le jeton devient inutilisable
  même avant expiration.
- Bot : le bot s'authentifie avec BOT_SERVICE_TOKEN (secret partagé) et indique
  l'identifiant Telegram de l'expéditeur. Ce compte Telegram doit avoir été LIÉ à
  un compte applicatif par un code à usage unique généré depuis le Web/API
  (le mot de passe n'est jamais saisi dans Telegram).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
import uuid

import jwt

from src.database.connection import get_connection
from src.security.tokens import _key

ACCESS_TTL_S = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60")) * 60
LINK_CODE_TTL_S = 600
AUDIENCE = "maintidoc-api"


def init_tables() -> None:
    from src.maintenance.service import init_schema

    init_schema()
    with get_connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS api_sessions (
            jti TEXT PRIMARY KEY, user_email TEXT NOT NULL, channel TEXT NOT NULL,
            created_at BIGINT NOT NULL, expires_at BIGINT NOT NULL, revoked_at BIGINT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS telegram_links (
            telegram_user_id BIGINT PRIMARY KEY, user_email TEXT NOT NULL,
            linked_at BIGINT NOT NULL, revoked_at BIGINT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS whatsapp_links (
            whatsapp_id TEXT PRIMARY KEY, user_email TEXT NOT NULL,
            linked_at BIGINT NOT NULL, revoked_at BIGINT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS telegram_link_codes (
            code_hash TEXT PRIMARY KEY, user_email TEXT NOT NULL,
            expires_at BIGINT NOT NULL, used_at BIGINT)""")
        conn.commit()


def authenticate_user(email: str, password: str) -> dict | None:
    from src.database.models import get_user_by_email, verify_password

    try:
        if not verify_password(email, password):
            return None
        user = get_user_by_email(email)
    except ValueError:
        return None
    return user if user and user.get("is_active") else None


def create_session(user: dict, channel: str = "web") -> tuple[str, int]:
    now = int(time.time())
    jti = uuid.uuid4().hex
    with get_connection() as conn:
        conn.execute("INSERT INTO api_sessions (jti, user_email, channel, created_at, expires_at) "
                     "VALUES (%s,%s,%s,%s,%s)", (jti, user["email"], channel, now, now + ACCESS_TTL_S))
        conn.commit()
    token = jwt.encode({"sub": user["email"], "role": user["role"], "jti": jti, "aud": AUDIENCE,
                        "iat": now, "exp": now + ACCESS_TTL_S}, _key("api-session"), algorithm="HS256")
    return token, ACCESS_TTL_S


def _active_user(email: str) -> dict | None:
    from src.database.models import get_user_by_email

    user = get_user_by_email(email)
    return user if user and user.get("is_active") else None


def user_from_token(token: str) -> dict | None:
    try:
        claims = jwt.decode(token, _key("api-session"), algorithms=["HS256"], audience=AUDIENCE,
                            options={"require": ["exp", "sub", "jti"]})
    except jwt.PyJWTError:
        return None
    with get_connection() as conn:
        row = conn.execute("SELECT user_email, revoked_at, expires_at FROM api_sessions WHERE jti=%s",
                           (claims["jti"],)).fetchone()
    if not row or row[1] is not None or row[2] < time.time() or row[0] != claims["sub"]:
        return None
    user = _active_user(claims["sub"])
    return {**user, "session_jti": claims["jti"]} if user else None


def revoke_session(jti: str) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE api_sessions SET revoked_at=%s WHERE jti=%s", (int(time.time()), jti))
        conn.commit()


# --- Liaison Telegram ------------------------------------------------------
def _hash_code(code: str) -> str:
    return hmac.new(_key("telegram-link"), code.strip().upper().encode(), hashlib.sha256).hexdigest()


def create_link_code(user: dict) -> tuple[str, int]:
    code = "-".join(secrets.token_hex(2).upper() for _ in range(3))     # ex. 4F2A-9C01-77BE
    with get_connection() as conn:
        conn.execute("INSERT INTO telegram_link_codes (code_hash, user_email, expires_at) VALUES (%s,%s,%s)",
                     (_hash_code(code), user["email"], int(time.time()) + LINK_CODE_TTL_S))
        conn.commit()
    return code, LINK_CODE_TTL_S


def consume_link_code(code: str, telegram_user_id: int | None = None, whatsapp_id: str | None = None) -> dict | None:
    """Lie le compte de messagerie (Telegram ou WhatsApp) au compte qui a généré le code."""
    if (telegram_user_id is None) == (whatsapp_id is None):
        raise ValueError("un seul canal de messagerie à la fois")
    now = int(time.time())
    with get_connection() as conn:
        row = conn.execute("SELECT user_email, expires_at, used_at FROM telegram_link_codes "
                           "WHERE code_hash=%s FOR UPDATE", (_hash_code(code),)).fetchone()
        if not row or row[2] is not None or row[1] < now:
            conn.rollback()
            return None
        conn.execute("UPDATE telegram_link_codes SET used_at=%s WHERE code_hash=%s", (now, _hash_code(code)))
        if whatsapp_id is not None:
            conn.execute("INSERT INTO whatsapp_links (whatsapp_id, user_email, linked_at) VALUES (%s,%s,%s) "
                         "ON CONFLICT (whatsapp_id) DO UPDATE SET user_email=EXCLUDED.user_email, "
                         "linked_at=EXCLUDED.linked_at, revoked_at=NULL", (str(whatsapp_id), row[0], now))
        else:
            conn.execute("INSERT INTO telegram_links (telegram_user_id, user_email, linked_at) VALUES (%s,%s,%s) "
                         "ON CONFLICT (telegram_user_id) DO UPDATE SET user_email=EXCLUDED.user_email, "
                         "linked_at=EXCLUDED.linked_at, revoked_at=NULL", (int(telegram_user_id), row[0], now))
        conn.commit()
    return _active_user(row[0])


def user_from_telegram(telegram_user_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT user_email FROM telegram_links WHERE telegram_user_id=%s AND revoked_at IS NULL",
                           (int(telegram_user_id),)).fetchone()
    return _active_user(row[0]) if row else None


def unlink_telegram(telegram_user_id: int) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE telegram_links SET revoked_at=%s WHERE telegram_user_id=%s",
                     (int(time.time()), int(telegram_user_id)))
        conn.commit()


def user_from_whatsapp(whatsapp_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT user_email FROM whatsapp_links WHERE whatsapp_id=%s AND revoked_at IS NULL",
                           (str(whatsapp_id),)).fetchone()
    return _active_user(row[0]) if row else None


def unlink_whatsapp(whatsapp_id: str) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE whatsapp_links SET revoked_at=%s WHERE whatsapp_id=%s", (int(time.time()), str(whatsapp_id)))
        conn.commit()


def bot_token_valid(token: str | None) -> bool:
    expected = os.getenv("BOT_SERVICE_TOKEN", "")
    return bool(expected) and len(expected) >= 24 and bool(token) and hmac.compare_digest(token, expected)
